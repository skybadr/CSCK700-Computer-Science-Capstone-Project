"""Follow-up 15d (Paper 1) - pre-specified analysis (see PROTOCOL.md).

  python analyse.py --split pilot   # mechanics check -> pilot/
  python analyse.py --split final   # reported analysis -> results/

Labels: best balance, derived separately for each repeat exactly as in
Exp 11 (evaluate_exam.labels): candidates in the order noop@1.0,
llmlingua2@0.7, 0.5, 0.3; a candidate is acceptable if its answer's AraBERT
BERTScore F1 (layer 9, raw text) against the SAME repeat's uncompressed answer
is >= tau = 0.65 (noop is 1.0 by definition); the label is the acceptable
candidate with the highest TCR, the first in candidate order on ties, and
noop if none is acceptable.

Policy measures per prompt and repeat: label agreement (choice == label),
below tau (chosen answer's F1 < tau), achieved compression (TCR of the chosen
text, cl100k), billed cost of the chosen call, QA gold match. Intervals:
10,000 paired bootstrap resamples of PROMPTS, each keeping all of its repeats
(seed 2026), 95% percentile intervals.
"""

import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT.parent / "10_final_benchmark"))
from api_runner import load_jsonl  # noqa: E402

TAU = 0.65
CANDS = ["noop@1.0", "llmlingua2@0.7", "llmlingua2@0.5", "llmlingua2@0.3"]
POLICIES = ["APCS-v2", "fixed 0.5", "category lookup", "no compression"]
B_RES, SEED = 10_000, 2026


def md5(t):
    return hashlib.md5(t.encode("utf-8")).hexdigest()[:16]


def label_of(f1, tcr):
    ok = [c for c in CANDS if f1[c] >= TAU]
    return max(ok, key=lambda c: tcr[c]) if ok else "noop@1.0"


def ci(a):
    return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]


def prompt_boot(n):
    return np.random.default_rng(SEED).integers(0, n, size=(B_RES, n))


def load(split):
    out = ROOT / ("pilot" if split == "pilot" else "results")
    cand = pd.read_csv(ROOT / "data" / "candidates.csv")
    cand = cand[cand.split == split].copy()
    cand["md5"] = cand.text.map(md5)
    resp = pd.DataFrame(load_jsonl(out / "responses.jsonl"))
    long = []
    for r in resp.itertuples():
        for c in r.candidates:
            long.append(dict(sample=r.sample, prompt_id=r.prompt_id, repeat=r.repeat, cand=c,
                             md5=r.text_md5, response=r.response, prompt_tokens=r.prompt_tokens,
                             completion_tokens=r.completion_tokens, cost=r.cost_usd,
                             finish_reason=r.finish_reason, model=r.model, started=r.started_utc))
    long = pd.DataFrame(long).merge(cand[["sample", "prompt_id", "cand", "md5", "tcr", "category"]],
                                    on=["sample", "prompt_id", "cand", "md5"], how="inner")
    return out, cand, resp, long


def score(long):
    from score_and_analyze import bertscore_f1
    ref = long[long.cand == "noop@1.0"].set_index(["sample", "prompt_id", "repeat"]).response
    long = long.copy()
    k = list(zip(long["sample"], long.prompt_id, long.repeat))
    long["ref"] = [ref.get(x) for x in k]
    m = (long.cand != "noop@1.0") & long.ref.notna()
    long["f1"] = np.nan
    long.loc[m, "f1"] = bertscore_f1(long.loc[m, "response"].tolist(), long.loc[m, "ref"].tolist(), "arabert")
    long.loc[long.cand == "noop@1.0", "f1"] = 1.0
    return long.drop(columns="ref")


def gold_map():
    g = {}
    for p in json.loads((PROJECT / "AraPromptBench_exam.json").read_text(encoding="utf-8"))["prompts"]:
        if p.get("gold_answers"):
            g[("stability", p["id"])] = p["gold_answers"]
    for p in json.loads((ROOT / "data" / "fresh_set.json").read_text(encoding="utf-8"))["prompts"]:
        if p.get("gold_answers"):
            g[("fresh", p["id"])] = p["gold_answers"]
    return g


def stability_report(lab):
    """lab: DataFrame index (prompt_id), columns repeats -> label."""
    reps = list(lab.columns)
    agree_all = (lab.nunique(axis=1) == 1).to_numpy(float)
    idx = prompt_boot(len(lab))
    pair = {f"r{a}-r{b}": float((lab[a] == lab[b]).mean()) for a, b in itertools.combinations(reps, 2)}
    # Fleiss' kappa over the four label categories
    counts = np.stack([(lab == c).sum(axis=1).to_numpy() for c in CANDS], axis=1)
    n_r = len(reps)
    p_j = counts.sum(0) / counts.sum()
    P_i = ((counts * (counts - 1)).sum(1)) / (n_r * (n_r - 1))
    kappa = (P_i.mean() - (p_j ** 2).sum()) / (1 - (p_j ** 2).sum())
    sets = Counter(" / ".join(sorted(set(r), key=CANDS.index)) for r in lab.itertuples(index=False)
                   if len(set(r)) > 1)
    trans = Counter()
    for a, b in itertools.combinations(reps, 2):
        for x, y in zip(lab[a], lab[b]):
            if x != y:
                trans[" <-> ".join(sorted([x, y], key=CANDS.index))] += 1
    return {"n_prompts": len(lab), "all_three_agree": round(float(agree_all.mean()), 4),
            "all_three_agree_ci95": ci(agree_all[idx].mean(1)),
            "pairwise_agreement": {k: round(v, 4) for k, v in pair.items()},
            "fleiss_kappa": round(float(kappa), 4),
            "label_distribution_by_repeat": {f"r{r}": lab[r].value_counts().to_dict() for r in reps},
            "label_sets_when_not_unanimous": dict(sets.most_common()),
            "pairwise_switches": dict(trans.most_common())}


def policy_tables(long, dec, lab, gold):
    """Per prompt x repeat outcome of each policy; returns dict of arrays (prompt x repeat)."""
    piv = {v: long.pivot_table(index=["prompt_id", "repeat"], columns="cand", values=v, aggfunc="first")
           for v in ["f1", "tcr", "cost"]}
    resp = long.set_index(["prompt_id", "repeat", "cand"]).response
    from qa_metrics import contains
    ids, reps = list(lab.index), list(lab.columns)
    dec = dec.set_index("prompt_id")
    res = {}
    for pol in POLICIES:
        acc = np.zeros((len(ids), len(reps)))
        below, tcr, cost, base = (np.zeros_like(acc) for _ in range(4))
        qa = np.full_like(acc, np.nan)
        for i, p in enumerate(ids):
            ch = dec.loc[p, pol]
            for j, r in enumerate(reps):
                acc[i, j] = float(ch == lab.loc[p, r])
                below[i, j] = float(piv["f1"].loc[(p, r), ch] < TAU)
                tcr[i, j] = piv["tcr"].loc[(p, r), ch]
                cost[i, j] = piv["cost"].loc[(p, r), ch]
                base[i, j] = piv["cost"].loc[(p, r), "noop@1.0"]
                if gold.get(p):
                    qa[i, j] = float(contains(resp.loc[(p, r, ch)], gold[p]))
        res[pol] = dict(acc=acc, below=below, tcr=tcr, cost=cost, base=base, qa=qa)
    return ids, res


def summarise(ids, res):
    n = len(ids)
    idx = prompt_boot(n)
    out = {}
    for pol, t in res.items():
        pm = {k: np.nanmean(v, axis=1) for k, v in t.items() if k in ("acc", "below", "tcr", "qa")}
        cs, bs = t["cost"].sum(1), t["base"].sum(1)
        qmask = ~np.isnan(pm["qa"])
        qi = prompt_boot(int(qmask.sum()))
        out[pol] = {"label_agreement": round(float(pm["acc"].mean()), 4), "label_agreement_ci95": ci(pm["acc"][idx].mean(1)),
                    "share_below_tau": round(float(pm["below"].mean()), 4), "share_below_tau_ci95": ci(pm["below"][idx].mean(1)),
                    "mean_tcr": round(float(pm["tcr"].mean()), 4), "mean_tcr_ci95": ci(pm["tcr"][idx].mean(1)),
                    "cost_change_vs_no_compression_pct": round(100 * (cs.sum() / bs.sum() - 1), 2),
                    "cost_change_ci95_pct": [round(100 * v, 2) for v in ci(cs[idx].sum(1) / bs[idx].sum(1) - 1)],
                    "total_cost_usd_all_repeats": round(float(cs.sum()), 6),
                    "qa_gold_match": None if not qmask.any() else round(float(pm["qa"][qmask].mean()), 4),
                    "qa_gold_match_ci95": None if not qmask.any() else ci(pm["qa"][qmask][qi].mean(1)),
                    "n_qa": int(qmask.sum())}
    return out


def paired(ids, res, a, b):
    n = len(ids)
    idx = prompt_boot(n)
    A, B = res[a], res[b]
    o = {"comparison": f"{a} minus {b}", "n_prompts": n}
    for k in ("acc", "below", "tcr"):
        d = np.nanmean(A[k], 1) - np.nanmean(B[k], 1)
        o[{"acc": "label_agreement_diff", "below": "below_tau_diff", "tcr": "tcr_diff"}[k]] = \
            {"diff": round(float(d.mean()), 4), "ci95": ci(d[idx].mean(1))}
    ca, cb, base = A["cost"].sum(1), B["cost"].sum(1), A["base"].sum(1)
    est = (ca.sum() - cb.sum()) / base.sum()
    bs = (ca[idx].sum(1) - cb[idx].sum(1)) / base[idx].sum(1)
    o["cost_change_diff_points"] = {"diff": round(100 * est, 2), "ci95": [round(100 * v, 2) for v in ci(bs)]}
    rel = ca.sum() / cb.sum() - 1
    o["charge_relative_pct"] = {"pct": round(100 * rel, 2),
                                "ci95": [round(100 * v, 2) for v in ci(ca[idx].sum(1) / cb[idx].sum(1) - 1)]}
    qa_a, qa_b = np.nanmean(A["qa"], 1), np.nanmean(B["qa"], 1)
    m = ~np.isnan(qa_a)
    if m.any():
        d = (qa_a - qa_b)[m]
        o["qa_gold_diff"] = {"n": int(m.sum()), "diff": round(float(d.mean()), 4),
                             "ci95": ci(d[prompt_boot(int(m.sum()))].mean(1))}
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], required=True)
    a = ap.parse_args()
    out, cand, resp, long = load(a.split)
    long = score(long)
    long.to_csv(out / "per_candidate.csv", index=False, encoding="utf-8-sig")
    dec = pd.read_csv(ROOT / "data" / "decisions.csv")
    gold = gold_map()
    report = {"split": a.split, "model_ids_returned": resp.model.value_counts().to_dict(),
              "call_dates_utc": [resp.started_utc.min(), resp.started_utc.max()],
              "n_calls": len(resp), "failed_attempts_logged": len(load_jsonl(out / "failures.jsonl")),
              "calls_needing_retry": int((resp.attempts > 1).sum()),
              "truncated_calls": int((resp.finish_reason == "length").sum()),
              "total_cost_usd": round(float(resp.cost_usd.sum()), 6),
              "cost_by_sample_usd": resp.groupby("sample").cost_usd.sum().round(6).to_dict(),
              "shared_input_prompt_repeats": len(json.loads((ROOT / "data" / f"shared_inputs_{a.split}.json")
                                                            .read_text(encoding="utf-8")))}
    for sample, g in long.groupby("sample"):
        f1 = g.pivot_table(index=["prompt_id", "repeat"], columns="cand", values="f1", aggfunc="first")
        tcr = g.pivot_table(index=["prompt_id", "repeat"], columns="cand", values="tcr", aggfunc="first")
        complete = f1.dropna().index
        labs = pd.Series({k: label_of(f1.loc[k], tcr.loc[k]) for k in complete})
        lab = labs.unstack()
        lab = lab.dropna()
        n_missing = g.prompt_id.nunique() - len(lab)
        sec = {"n_prompts_complete": len(lab), "n_prompts_dropped_incomplete": int(n_missing),
               "repeats": list(map(int, lab.columns))}
        if len(lab.columns) > 1:
            sec["label_stability"] = stability_report(lab)
            cats = g.drop_duplicates("prompt_id").set_index("prompt_id").category
            sec["label_stability_by_category"] = {
                c: {"n": int((cats.loc[lab.index] == c).sum()),
                    "all_three_agree": round(float((lab.loc[cats.loc[lab.index] == c].nunique(axis=1) == 1).mean()), 4)}
                for c in ["instruction", "summarisation", "qa", "creative"]}
            # noop-to-noop repeat agreement (context for label noise)
            noop = g[g.cand == "noop@1.0"].pivot_table(index="prompt_id", columns="repeat", values="response",
                                                       aggfunc="first").loc[lab.index]
            from score_and_analyze import bertscore_f1
            pairs = list(itertools.combinations(lab.columns, 2))
            f = np.concatenate([bertscore_f1(noop[x].tolist(), noop[y].tolist(), "arabert") for x, y in pairs])
            sec["uncompressed_repeat_f1"] = {"pairs": len(f), "mean": round(float(f.mean()), 4),
                                             "share_below_tau": round(float((f < TAU).mean()), 4),
                                             "identical_text_share": round(float(np.mean(
                                                 [noop.loc[p, x] == noop.loc[p, y] for x, y in pairs for p in noop.index])), 4)}
        if sample == "stability":
            ev = pd.read_csv(PROJECT / "experiments" / "11_fresh_exam" / "results" / "exam_results.csv")
            ev["cand"] = ev.method + "@" + ev.target_rate.astype(str)
            ev = ev[ev.prompt_id.isin(lab.index) & ev.cand.isin(CANDS)]
            f0 = ev.pivot_table(index="prompt_id", columns="cand", values="out_f1_arabert")
            t0 = ev.pivot_table(index="prompt_id", columns="cand", values="tcr")
            orig = pd.Series({p: label_of(f0.loc[p], t0.loc[p]) for p in lab.index})
            sec["agreement_with_original_exam_label"] = {
                "share_of_repeat_labels_equal_original": round(float((lab.to_numpy(dtype=object) == np.asarray(orig, dtype=object)[:, None]).mean()), 4),
                "all_three_equal_original": round(float((lab.eq(orig, axis=0).all(axis=1)).mean()), 4)}
        dsub = dec[(dec["sample"] == sample) & (dec.prompt_id.isin(lab.index))]
        ids, res = policy_tables(g, dsub, lab, {p: gold[(sample, p)] for p in lab.index if (sample, p) in gold})
        sec["policies"] = summarise(ids, res)
        sec["paired"] = [paired(ids, res, "APCS-v2", "fixed 0.5"), paired(ids, res, "APCS-v2", "category lookup"),
                         paired(ids, res, "APCS-v2", "no compression")]
        cats = g.drop_duplicates("prompt_id").set_index("prompt_id").category
        sec["policies_by_category_descriptive"] = {}
        for c in ["instruction", "summarisation", "qa", "creative"]:
            sel = [i for i, p in enumerate(ids) if cats[p] == c]
            if sel:
                sub = {pol: {k: v[sel] for k, v in t.items()} for pol, t in res.items()}
                sec["policies_by_category_descriptive"][c] = {
                    pol: {"label_agreement": round(float(t["acc"].mean()), 3),
                          "below_tau": round(float(t["below"].mean()), 3),
                          "mean_tcr": round(float(t["tcr"].mean()), 3),
                          "cost_change_pct": round(100 * (t["cost"].sum() / t["base"].sum() - 1), 1)}
                    for pol, t in sub.items()}
        sec["label_distribution_all_repeats"] = pd.Series(lab.values.ravel()).value_counts(normalize=True).round(4).to_dict()
        report[sample] = sec
    (out / "aggregate_results.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["model_ids_returned", "n_calls", "total_cost_usd"]}, default=str))
    print("wrote", out / "aggregate_results.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
