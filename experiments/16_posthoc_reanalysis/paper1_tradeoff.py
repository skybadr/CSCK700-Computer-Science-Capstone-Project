"""Exp 16a (post hoc) - selector trade-off analyses.

Three post hoc analyses of the selector (Exp 10, 11, 15 data). None
changes the pre-specified H1/H2 results, the frozen APCS-v2 tree, the data
splits or any stored response. No new API calls.

1. Regret. For prompt i and candidate c, utility u = TCR(c) - lam * [F(c) < tau].
   The oracle takes the candidate with the largest u (at lam = 1 this is exactly
   the best-balance label, because every TCR < 1). Regret = u(oracle) - u(chosen).
   It splits into compression forgone (oracle TCR minus chosen TCR when the chosen
   answer meets tau) and a failure penalty. Gap closed = share of the single-best
   fixed policy's regret that a policy removes, with the single best fixed policy
   chosen on development data (standard algorithm-selection practice).
2. Matched compression on the exam: a prompt-independent mixture of fixed 0.7
   and 0.5, weighted to match APCS-v2's mean TCR (as already done on the
   transfer set in Exp 15).
3. A learned predict-then-select baseline. Gradient-boosted regressors, fitted
   only on the 800 development prompts, predict answer F1 for each LLMLingua-2
   rate from the APCS-v2 features. The policy picks the most compressive rate
   whose predicted F1 >= tau + delta, else no compression. Hyperparameters and
   delta are chosen by 10-fold cross-validation on development data, once by
   label agreement (the criterion used for APCS-v2) and once by regret (lam = 1).

Evaluated on the 400-prompt exam (original responses) and on both Exp 15
samples (three repeats, labels per repeat, prompt-clustered bootstrap).
Also reports APCS-v2 vs fixed 0.5 without creative prompts, with intervals.

Output: results/paper1_tradeoff.json
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
EXP10 = EXP / "10_final_benchmark" / "results"
EXP11 = EXP / "11_fresh_exam" / "results"
EXP15 = EXP / "15_followup_paper1_label_stability"
OUT = ROOT / "results"
sys.path.insert(0, str(EXP / "11_fresh_exam"))
from protect import has_length_instruction  # noqa: E402

TAU = 0.65
SEED, B = 2026, 10_000
CANDS = ["noop@1.0", "llmlingua2@0.7", "llmlingua2@0.5", "llmlingua2@0.3"]
COMP = ["llmlingua2@0.3", "llmlingua2@0.5", "llmlingua2@0.7"]   # most compressive first
CATS = ["instruction", "summarisation", "qa", "creative"]
FEATURES = ["token_count", "structural_complexity", "fragmentation_ratio",
            "morphological_density", "has_length_instruction"] + [f"cat_{c}" for c in CATS]
LOOKUP = {"instruction": "llmlingua2@0.3", "summarisation": "llmlingua2@0.3",
          "qa": "llmlingua2@0.5", "creative": "llmlingua2@0.7"}
LAMS = [0.25, 0.5, 1.0]
GBM_GRID = [dict(max_depth=d, n_estimators=n, learning_rate=0.05, subsample=0.8)
            for d, n in itertools.product([2, 3], [100, 300])]
DELTAS = [-0.05, -0.025, 0.0, 0.025, 0.05, 0.075, 0.1]


# --------------------------------------------------------------------- data
def dev_data():
    fr = pd.read_csv(EXP10 / "final_results.csv")
    dev = fr[(fr.origin == "v2") & (fr.split == "dev")].copy()
    dev["cand"] = dev.method + "@" + dev.target_rate.astype(str)
    dev = dev[dev.cand.isin(CANDS)]
    tcr = dev.pivot_table(index="prompt_id", columns="cand", values="tcr")[CANDS]
    f1 = dev.pivot_table(index="prompt_id", columns="cand", values="out_f1_arabert")[CANDS]
    feats = pd.read_csv(EXP10 / "features_final.csv").set_index("prompt_id")
    noop = dev[dev.method == "noop"].set_index("prompt_id")
    X = feats.loc[noop.index, FEATURES[:4]].copy()
    X["has_length_instruction"] = noop.compressed.map(has_length_instruction).astype(int)
    for c in CATS:
        X[f"cat_{c}"] = (noop.category == c).astype(int)
    ids = list(X.index)
    return X.loc[ids, FEATURES], tcr.loc[ids], f1.loc[ids], noop.category.loc[ids]


def exam_data():
    r = pd.read_csv(EXP11 / "exam_results.csv")
    r["cand"] = r.method + "@" + r.target_rate.astype(str)
    r = r[r.cand.isin(CANDS)]
    piv = {v: r.pivot_table(index="prompt_id", columns="cand", values=v)[CANDS]
           for v in ["tcr", "out_f1_arabert", "cost_usd"]}
    feats = pd.read_csv(EXP11 / "exam_features.csv").set_index("prompt_id")
    ids = [p for p in feats.index if p in piv["tcr"].index
           and piv["out_f1_arabert"].loc[p].notna().all()]
    return feats.loc[ids], piv["tcr"].loc[ids], piv["out_f1_arabert"].loc[ids], \
        piv["cost_usd"].loc[ids], feats.loc[ids, "task_category"]


def exp15_data():
    pc = pd.read_csv(EXP15 / "results" / "per_candidate.csv")
    fresh = pd.read_csv(EXP15 / "data" / "fresh_features.csv").set_index("prompt_id")
    exam = pd.read_csv(EXP11 / "exam_features.csv").set_index("prompt_id")
    out = {}
    for s, feats in [("fresh", fresh), ("stability", exam)]:
        d = pc[pc["sample"] == s]
        tcr = d.pivot_table(index=["prompt_id", "repeat"], columns="cand", values="tcr")[CANDS]
        f1 = d.pivot_table(index=["prompt_id", "repeat"], columns="cand", values="f1")[CANDS]
        cost = d.pivot_table(index=["prompt_id", "repeat"], columns="cand", values="cost")[CANDS]
        ids = sorted(d.prompt_id.unique())
        out[s] = dict(X=feats.loc[ids], tcr=tcr, f1=f1, cost=cost,
                      cat=feats.loc[ids, "task_category"], ids=ids)
    return out


# ------------------------------------------------------------------ helpers
def walk(tree, row):
    while "leaf" not in tree:
        tree = tree["le"] if row[tree["feature"]] <= tree["threshold"] else tree["gt"]
    return tree["leaf"]


def best_balance(tcr_row, f1_row):
    ok = [c for c in CANDS if f1_row[c] >= TAU]
    return max(ok, key=lambda c: tcr_row[c]) if ok else "noop@1.0"


def utility(tcr_row, f1_row, c, lam):
    return tcr_row[c] - lam * float(f1_row[c] < TAU)


def regret_parts(tcr_row, f1_row, c, lam):
    """returns regret, forgone compression, failure indicator"""
    best = max(utility(tcr_row, f1_row, k, lam) for k in CANDS)
    u = utility(tcr_row, f1_row, c, lam)
    fail = float(f1_row[c] < TAU)
    bb = best_balance(tcr_row, f1_row)
    forgone = (tcr_row[bb] - tcr_row[c]) if not fail else 0.0
    return best - u, max(forgone, 0.0), fail


class PredictSelect:
    """Per-rate gradient-boosted F1 regressors; pick most compressive predicted-safe rate."""

    def __init__(self, params, delta):
        self.params, self.delta = params, delta

    def fit(self, X, f1):
        self.models = {c: GradientBoostingRegressor(random_state=SEED, **self.params)
                       .fit(X.to_numpy(float), f1[c].to_numpy(float)) for c in COMP}
        return self

    def predict_f1(self, X):
        return pd.DataFrame({c: m.predict(X[FEATURES].to_numpy(float))
                             for c, m in self.models.items()}, index=X.index)

    def choose_from_pred(self, pred):
        out = []
        for _, row in pred.iterrows():
            ok = [c for c in COMP if row[c] >= TAU + self.delta]
            out.append(ok[0] if ok else "noop@1.0")
        return pd.Series(out, index=pred.index)

    def choose(self, X):
        return self.choose_from_pred(self.predict_f1(X))


def tune_predict_select(X, tcr, f1, labels):
    """10-fold CV on dev; returns best config by agreement and by regret (lam=1)."""
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    folds = list(skf.split(X, labels))
    grid = {}
    for gi, params in enumerate(GBM_GRID):
        preds = pd.DataFrame(index=X.index, columns=COMP, dtype=float)
        for tr, te in folds:
            m = PredictSelect(params, 0.0).fit(X.iloc[tr], f1.iloc[tr])
            preds.iloc[te] = m.predict_f1(X.iloc[te]).to_numpy()
        for delta in DELTAS:
            ch = PredictSelect(params, delta).choose_from_pred(preds)
            agree = float(np.mean(ch.to_numpy() == labels))
            reg = float(np.mean([regret_parts(tcr.loc[p], f1.loc[p], ch[p], 1.0)[0]
                                 for p in X.index]))
            grid[(gi, delta)] = {"cv_agreement": round(agree, 4), "cv_regret_lam1": round(reg, 4)}
    by_agree = max(grid, key=lambda k: (grid[k]["cv_agreement"], -grid[k]["cv_regret_lam1"]))
    by_regret = min(grid, key=lambda k: (grid[k]["cv_regret_lam1"], -grid[k]["cv_agreement"]))
    return grid, by_agree, by_regret


def boot(vals_by_prompt, seed=SEED):
    """percentile CI of the mean of per-prompt values (repeats already averaged)."""
    v = np.asarray(vals_by_prompt, float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(B, len(v)))
    bs = v[idx].mean(1)
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


# --------------------------------------------------------------- evaluation
def per_prompt_metrics(choice, tcr, f1, cost, ids, repeats=None):
    """choice: Series prompt -> cand. Returns per-prompt frame (averaged over repeats)."""
    rows = []
    for p in ids:
        reps = repeats(p) if repeats else [None]
        acc = {k: [] for k in ["agree", "fail", "tcr", "cost", "base", "forgone"]
               + [f"regret_{l}" for l in LAMS]}
        for r in reps:
            key = (p, r) if r is not None else p
            t, f = tcr.loc[key], f1.loc[key]
            c = choice[p]
            acc["agree"].append(float(c == best_balance(t, f)))
            acc["fail"].append(float(f[c] < TAU))
            acc["tcr"].append(float(t[c]))
            acc["cost"].append(float(cost.loc[key, c]))
            acc["base"].append(float(cost.loc[key, "noop@1.0"]))
            acc["forgone"].append(regret_parts(t, f, c, 1.0)[1])
            for lam in LAMS:
                acc[f"regret_{lam}"].append(regret_parts(t, f, c, lam)[0])
        rows.append({k: (np.sum(v) if k in ("cost", "base") else np.mean(v)) for k, v in acc.items()}
                    | {"prompt_id": p})
    return pd.DataFrame(rows).set_index("prompt_id")


def summarise(m):
    out = {"label_agreement": round(float(m.agree.mean()), 4), "agreement_ci95": boot(m.agree),
           "below_tau": round(float(m.fail.mean()), 4),
           "mean_tcr": round(float(m.tcr.mean()), 4),
           "forgone_tcr_when_safe": round(float(m.forgone.mean()), 4),
           "cost_vs_none_pct": round(100 * float(m.cost.sum() / m.base.sum() - 1), 2)}
    for lam in LAMS:
        out[f"regret_lam{lam}"] = round(float(m[f"regret_{lam}"].mean()), 4)
        out[f"regret_lam{lam}_ci95"] = boot(m[f"regret_{lam}"])
    return out


def paired(ma, mb, col):
    d = (ma[col] - mb[col]).to_numpy(float)
    return {"diff": round(float(d.mean()), 4), "ci95": boot(d)}


def ratio_diff(ma, mb):
    """relative total-cost difference a vs b with paired prompt bootstrap."""
    a, b = ma.cost.to_numpy(float), mb.cost.to_numpy(float)
    idx = np.random.default_rng(SEED).integers(0, len(a), size=(B, len(a)))
    bs = a[idx].sum(1) / b[idx].sum(1) - 1
    return {"pct": round(100 * float(a.sum() / b.sum() - 1), 2),
            "ci95_pct": [round(100 * float(np.percentile(bs, q)), 2) for q in (2.5, 97.5)]}


def gap_closed(reg_policy, reg_sbs):
    return None if reg_sbs == 0 else round(float((reg_sbs - reg_policy) / reg_sbs), 4)


def mixture_matched(metrics, target_tcr):
    """prompt-independent mixture of fixed 0.7 and 0.5 matching target mean TCR."""
    t7, t5 = metrics["fixed 0.7"].tcr.mean(), metrics["fixed 0.5"].tcr.mean()
    w5 = float(np.clip((target_tcr - t7) / (t5 - t7), 0, 1))
    mix_fail = w5 * metrics["fixed 0.5"].fail + (1 - w5) * metrics["fixed 0.7"].fail
    mix_reg = {lam: w5 * metrics["fixed 0.5"][f"regret_{lam}"]
               + (1 - w5) * metrics["fixed 0.7"][f"regret_{lam}"] for lam in LAMS}
    return w5, mix_fail, mix_reg


def evaluate_set(name, X, tcr, f1, cost, cat, ids, policies, sbs_name, repeats=None):
    metrics = {k: per_prompt_metrics(ch, tcr, f1, cost, ids, repeats) for k, ch in policies.items()}
    summ = {k: summarise(m) for k, m in metrics.items()}
    for k in summ:
        summ[k]["gap_closed_vs_sbs_lam1"] = gap_closed(summ[k]["regret_lam1.0"],
                                                      summ[sbs_name]["regret_lam1.0"])
    comps = {}
    for a, b in [("APCS-v2", "fixed 0.5"), ("APCS-v2", "fixed 0.7"), ("APCS-v2", "category lookup"),
                 ("predict-select (agreement-tuned)", "APCS-v2"),
                 ("predict-select (regret-tuned)", "APCS-v2"),
                 ("predict-select (regret-tuned)", "fixed 0.7")]:
        comps[f"{a} minus {b}"] = {
            "agreement_pp": {k: round(100 * v, 2) if isinstance(v, float) else [round(100 * x, 2) for x in v]
                             for k, v in paired(metrics[a], metrics[b], "agree").items()},
            "below_tau_pp": {k: round(100 * v, 2) if isinstance(v, float) else [round(100 * x, 2) for x in v]
                             for k, v in paired(metrics[a], metrics[b], "fail").items()},
            "mean_tcr": paired(metrics[a], metrics[b], "tcr"),
            "regret_lam1": paired(metrics[a], metrics[b], "regret_1.0"),
            "regret_lam0.5": paired(metrics[a], metrics[b], "regret_0.5"),
            "total_cost_relative": ratio_diff(metrics[a], metrics[b])}
    # matched compression: tree vs mixture of fixed 0.7/0.5 at the tree's mean TCR
    w5, mix_fail, mix_reg = mixture_matched(metrics, metrics["APCS-v2"].tcr.mean())
    tree = metrics["APCS-v2"]
    matched = {"weight_fixed_0.5": round(w5, 4),
               "tree_below_tau": round(float(tree.fail.mean()), 4),
               "mixture_below_tau": round(float(mix_fail.mean()), 4),
               "tree_minus_mixture_below_tau_pp": {
                   "diff": round(100 * float((tree.fail - mix_fail).mean()), 2),
                   "ci95": [round(100 * x, 2) for x in boot(tree.fail - mix_fail)]},
               "tree_minus_mixture_regret_lam1": {
                   "diff": round(float((tree["regret_1.0"] - mix_reg[1.0]).mean()), 4),
                   "ci95": boot(tree["regret_1.0"] - mix_reg[1.0])}}
    # without creative prompts
    nc = [p for p in ids if cat[p] != "creative"]
    no_creative = {"n_prompts": len(nc),
                   "APCS-v2_minus_fixed_0.5_agreement_pp": {
                       k: round(100 * v, 2) if isinstance(v, float) else [round(100 * x, 2) for x in v]
                       for k, v in paired(metrics["APCS-v2"].loc[nc], metrics["fixed 0.5"].loc[nc],
                                          "agree").items()},
                   "APCS-v2_minus_fixed_0.5_below_tau_pp": {
                       k: round(100 * v, 2) if isinstance(v, float) else [round(100 * x, 2) for x in v]
                       for k, v in paired(metrics["APCS-v2"].loc[nc], metrics["fixed 0.5"].loc[nc],
                                          "fail").items()},
                   "APCS-v2_minus_fixed_0.5_regret_lam1": paired(
                       metrics["APCS-v2"].loc[nc], metrics["fixed 0.5"].loc[nc], "regret_1.0"),
                   "agreement": {k: round(float(metrics[k].loc[nc].agree.mean()), 4)
                                 for k in policies}}
    by_task = {c: {k: {"agreement": round(float(metrics[k].loc[[p for p in ids if cat[p] == c]].agree.mean()), 4),
                       "below_tau": round(float(metrics[k].loc[[p for p in ids if cat[p] == c]].fail.mean()), 4),
                       "regret_lam1": round(float(metrics[k].loc[[p for p in ids if cat[p] == c]]["regret_1.0"].mean()), 4)}
                   for k in policies} for c in CATS}
    return {"sample": name, "n_prompts": len(ids), "policies": summ, "paired": comps,
            "matched_compression": matched, "without_creative": no_creative,
            "by_task_descriptive": by_task}


def policies_for(X, cat, ids, v2, ps_agree, ps_regret):
    pol = {"APCS-v2": pd.Series([walk(v2["tree"], X.loc[p]) for p in ids], index=ids),
           "category lookup": pd.Series([LOOKUP[cat[p]] for p in ids], index=ids),
           "no compression": pd.Series("noop@1.0", index=ids)}
    for r in ("0.7", "0.5", "0.3"):
        pol[f"fixed {r}"] = pd.Series(f"llmlingua2@{r}", index=ids)
    pol["predict-select (agreement-tuned)"] = ps_agree.choose(X.loc[ids])
    pol["predict-select (regret-tuned)"] = ps_regret.choose(X.loc[ids])
    return pol


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v2 = json.loads((EXP11 / "selectors" / "apcs_v2.json").read_text(encoding="utf-8"))
    Xd, tcr_d, f1_d, cat_d = dev_data()
    lab_d = np.array([best_balance(tcr_d.loc[p], f1_d.loc[p]) for p in Xd.index])

    # single best fixed policy on dev, by regret (lam = 1)
    dev_fixed = {}
    for c in CANDS:
        dev_fixed[c] = float(np.mean([regret_parts(tcr_d.loc[p], f1_d.loc[p], c, 1.0)[0]
                                      for p in Xd.index]))
    sbs = min(dev_fixed, key=dev_fixed.get)
    sbs_name = {"noop@1.0": "no compression"}.get(sbs, f"fixed {sbs.split('@')[1]}")

    grid, k_agree, k_regret = tune_predict_select(Xd, tcr_d, f1_d, lab_d)
    ps_agree = PredictSelect(GBM_GRID[k_agree[0]], k_agree[1]).fit(Xd, f1_d)
    ps_regret = PredictSelect(GBM_GRID[k_regret[0]], k_regret[1]).fit(Xd, f1_d)
    # APCS-v2's own dev CV numbers are in selector_design.json; report dev fit of the
    # predict-select policies for reference
    res = {"note": "Post hoc analyses. Pre-specified H1/H2 unchanged.",
           "tau": TAU, "bootstrap": {"resamples": B, "seed": SEED, "unit": "prompt (repeats kept together)"},
           "utility": "u = TCR - lambda * 1[F < tau]; regret = max_c u - u(chosen)",
           "dev_regret_lam1_fixed_policies": {k: round(v, 4) for k, v in dev_fixed.items()},
           "single_best_fixed_on_dev_lam1": sbs_name,
           "predict_select": {
               "model": "GradientBoostingRegressor per LLMLingua-2 rate, APCS-v2 features",
               "agreement_tuned": {"params": GBM_GRID[k_agree[0]], "delta": k_agree[1], **grid[k_agree]},
               "regret_tuned": {"params": GBM_GRID[k_regret[0]], "delta": k_regret[1], **grid[k_regret]},
               "cv_grid": {f"g{k[0]}_d{k[1]}": v for k, v in grid.items()}}}

    Xe, tcr_e, f1_e, cost_e, cat_e = exam_data()
    ids_e = list(Xe.index)
    pol_e = policies_for(Xe, cat_e, ids_e, v2, ps_agree, ps_regret)
    res["exam"] = evaluate_set("exam (original responses)", Xe, tcr_e, f1_e, cost_e, cat_e,
                               ids_e, pol_e, sbs_name)

    e15 = exp15_data()
    for s in ("fresh", "stability"):
        d = e15[s]
        reps = lambda p, d=d: sorted(r for (q, r) in d["tcr"].index if q == p)
        pol = policies_for(d["X"], d["cat"], d["ids"], v2, ps_agree, ps_regret)
        res[f"exp15_{s}"] = evaluate_set(f"Exp 15 {s} (3 repeats)", d["X"], d["tcr"], d["f1"],
                                         d["cost"], d["cat"], d["ids"], pol, sbs_name, reps)

    (OUT / "paper1_tradeoff.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("single best fixed on dev:", sbs_name, {k: round(v, 3) for k, v in dev_fixed.items()})
    print("predict-select agreement-tuned:", res["predict_select"]["agreement_tuned"])
    print("predict-select regret-tuned:", res["predict_select"]["regret_tuned"])
    for s in ("exam", "exp15_fresh", "exp15_stability"):
        print(f"\n== {s}")
        for k, v in res[s]["policies"].items():
            print(f"  {k:34s} agree {v['label_agreement']:.3f} below {v['below_tau']:.3f} "
                  f"TCR {v['mean_tcr']:.3f} R1 {v['regret_lam1.0']:.3f} R.5 {v['regret_lam0.5']:.3f} "
                  f"R.25 {v['regret_lam0.25']:.3f} gap {v['gap_closed_vs_sbs_lam1']} cost {v['cost_vs_none_pct']:+.1f}%")
        print("  matched:", res[s]["matched_compression"])
        print("  no creative:", res[s]["without_creative"]["APCS-v2_minus_fixed_0.5_agreement_pp"],
              res[s]["without_creative"]["APCS-v2_minus_fixed_0.5_regret_lam1"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
