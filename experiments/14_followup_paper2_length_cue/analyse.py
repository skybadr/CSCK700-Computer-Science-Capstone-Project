"""Follow-up 14d (Paper 2) - pre-specified analysis (see PROTOCOL.md).

  python analyse.py --split pilot   # mechanics check only -> pilot/
  python analyse.py --split final   # the reported analysis -> results/

Primary:  B (payload + cue) vs A (payload only)
Control:  B vs C (payload + token-matched neutral phrase)
Separate: compressors U vs P vs S; completion cap K vs P (and vs U, S)

Cost = billed input x $0.20/M + billed output x $1.20/M. Percentage change
in the total charge uses summed costs: sum(X)/sum(Y) - 1. Intervals are 95%
percentile intervals from 10,000 paired bootstrap resamples of prompts
(seed 2026). Truncated answers stay in. Similarity, gold-answer matching and
length compliance are automated measures.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "10_final_benchmark"))
from api_runner import load_jsonl  # noqa: E402

TAU = 0.65
B_RES, SEED = 10_000, 2026
CONDS = ["U", "U_rep", "P", "S", "K", "A", "B", "C"]

# ---------------------------------------------------------------- compliance
LIST_ITEM = re.compile(r"^\s*(?:[-*•–·]|\d+\s*[.)\-]|[٠-٩]+\s*[.)\-])\s+", re.M)
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def clean(t):
    return re.sub(r"[*_#`>|]", " ", t or "")


def n_words(t):
    return len(WORD.findall(clean(t)))


def n_sentences(t):
    parts = re.split(r"(?<=[.!؟?…])\s+|\n+", clean(t).strip())
    return sum(1 for s in parts if WORD.search(s))


def n_list_items(t):
    return len(LIST_ITEM.findall(t or ""))


def complies(t, c):
    """True/False for a measurable constraint, None for brevity (no measure)."""
    if not c:
        return None
    if "max_words" in c:
        return n_words(t) <= c["max_words"]
    if "max_sentences" in c:
        return n_sentences(t) <= c["max_sentences"]
    if "bullets" in c:
        return n_list_items(t) == c["bullets"]
    return None


# ----------------------------------------------------------------- bootstrap
def boot_idx(n):
    rng = np.random.default_rng(SEED)
    return rng.integers(0, n, size=(B_RES, n))


def ci(a):
    return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]


def ratio_change(x, y, idx):
    """sum(x)/sum(y) - 1 with paired bootstrap over prompts."""
    est = x.sum() / y.sum() - 1
    bs = x[idx].sum(1) / y[idx].sum(1) - 1
    return {"pct": round(100 * est, 2), "ci95_pct": [round(100 * v, 2) for v in ci(bs)]}


def mean_diff(x, y, idx):
    d = x - y
    return {"diff": round(float(d.mean()), 4), "ci95": ci(d[idx].mean(1))}


def compare(w, x, y, label):
    """w: wide frame (one row per prompt); compares condition x with y."""
    sub = w.dropna(subset=[f"cost_{x}", f"cost_{y}"])
    n = len(sub)
    idx = boot_idx(n)
    g = lambda col, c: sub[f"{col}_{c}"].to_numpy(dtype=float)
    out = {"comparison": label, "n_prompts": n,
           "total_charge_change": ratio_change(g("cost", x), g("cost", y), idx),
           "billed_input_tokens": {"sum_x": int(g("in", x).sum()), "sum_y": int(g("in", y).sum()),
                                   "mean_diff": mean_diff(g("in", x), g("in", y), idx)},
           "output_tokens": {"mean_x": round(float(g("out", x).mean()), 1),
                             "mean_y": round(float(g("out", y).mean()), 1),
                             "total_change": ratio_change(g("out", x), g("out", y), idx),
                             "mean_diff": mean_diff(g("out", x), g("out", y), idx)},
           "output_words_mean_diff": mean_diff(g("words", x), g("words", y), idx)}
    for col in ["f1", "below_tau"]:
        if f"{col}_{x}" in sub and f"{col}_{y}" in sub:
            s2 = sub.dropna(subset=[f"{col}_{x}", f"{col}_{y}"])
            if len(s2):
                i2 = boot_idx(len(s2))
                out[col] = {"n": len(s2), "mean_x": round(float(s2[f"{col}_{x}"].mean()), 4),
                            "mean_y": round(float(s2[f"{col}_{y}"].mean()), 4),
                            "diff": mean_diff(s2[f"{col}_{x}"].to_numpy(float),
                                              s2[f"{col}_{y}"].to_numpy(float), i2)}
    for col in ["gold", "comply"]:
        s2 = sub.dropna(subset=[f"{col}_{x}", f"{col}_{y}"])
        if len(s2):
            i2 = boot_idx(len(s2))
            out[col] = {"n": len(s2), "rate_x": round(float(s2[f"{col}_{x}"].mean()), 4),
                        "rate_y": round(float(s2[f"{col}_{y}"].mean()), 4),
                        "diff": mean_diff(s2[f"{col}_{x}"].to_numpy(float),
                                          s2[f"{col}_{y}"].to_numpy(float), i2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], required=True)
    ap.add_argument("--no-score", action="store_true", help="skip BERTScore (mechanics check)")
    a = ap.parse_args()
    outdir = ROOT / ("pilot" if a.split == "pilot" else "results")
    meta = {p["id"]: p for p in json.loads((ROOT / "data" / "length_cue_set.json")
                                         .read_text(encoding="utf-8"))["prompts"] if p["split"] == a.split}
    cond = pd.DataFrame([r for r in load_jsonl(ROOT / "data" / "conditions.jsonl") if r["split"] == a.split])
    resp = pd.DataFrame(load_jsonl(outdir / "responses.jsonl"))
    fails = load_jsonl(outdir / "failures.jsonl")
    df = cond.merge(resp[["prompt_id", "condition", "response", "prompt_tokens", "completion_tokens",
                          "finish_reason", "cost_usd", "model", "attempts", "started_utc"]],
                    on=["prompt_id", "condition"], how="left")
    df["words"] = df.response.map(lambda t: n_words(t) if isinstance(t, str) else np.nan)
    df["truncated"] = df.finish_reason == "length"
    from qa_metrics import contains
    df["gold"] = [float(contains(t, meta[p]["gold_answers"])) if meta[p].get("gold_answers")
                  and isinstance(t, str) else np.nan for p, t in zip(df.prompt_id, df.response)]
    # compliance with the prompt's own cue constraint, measured in every
    # condition (for A, C, P, K it asks whether the answer meets it anyway)
    df["comply"] = [complies(t, meta[p]["cue_constraint"]) if isinstance(t, str) else None
                    for p, t in zip(df.prompt_id, df.response)]
    df["comply"] = df.comply.map(lambda v: np.nan if v is None else float(v))

    # similarity to the uncompressed answer (U); U_rep vs U is the noise reference
    ref = df[df.condition == "U"].set_index("prompt_id").response
    df["f1"] = np.nan
    if not a.split == "pilot" or not a.no_score:
        from score_and_analyze import bertscore_f1
        m = (df.condition != "U") & df.response.notna() & df.prompt_id.map(ref.notna())
        df.loc[m, "f1"] = bertscore_f1(df.loc[m, "response"].tolist(),
                                       ref.loc[df.loc[m, "prompt_id"]].tolist(), "arabert")
        df.loc[df.condition == "U", "f1"] = 1.0
    df["below_tau"] = np.where(df.f1.notna(), (df.f1 < TAU).astype(float), np.nan)
    df.to_csv(outdir / "per_call.csv", index=False, encoding="utf-8-sig")

    cols = {"cost_usd": "cost", "prompt_tokens": "in", "completion_tokens": "out", "words": "words",
            "f1": "f1", "below_tau": "below_tau", "gold": "gold", "comply": "comply"}
    w = df.pivot(index="prompt_id", columns="condition", values=list(cols))
    w.columns = [f"{cols[v]}_{c}" for v, c in w.columns]
    w["task"] = w.index.map(lambda p: meta[p]["task"])
    w["cue_type"] = w.index.map(lambda p: meta[p]["cue_type"])

    per_cond = {}
    for c in CONDS:
        s = df[df.condition == c]
        per_cond[c] = {"n_answered": int(s.response.notna().sum()),
                       "billed_input_sum": int(s.prompt_tokens.sum()),
                       "billed_input_mean": round(float(s.prompt_tokens.mean()), 1),
                       "billed_output_sum": int(s.completion_tokens.sum()),
                       "output_tokens_mean": round(float(s.completion_tokens.mean()), 1),
                       "output_words_mean": round(float(s.words.mean()), 1),
                       "total_cost_usd": round(float(s.cost_usd.sum()), 6),
                       "truncated": int(s.truncated.sum()),
                       "mean_f1_vs_U": None if s.f1.isna().all() else round(float(s.f1.mean()), 4),
                       "share_below_tau": None if s.below_tau.isna().all() else round(float(s.below_tau.mean()), 4),
                       "qa_gold_match": None if s.gold.isna().all() else round(float(s.gold.mean()), 4),
                       "compliance_measurable": None if s.comply.isna().all() else round(float(s.comply.mean()), 4),
                       "n_measurable": int(s.comply.notna().sum())}

    res = {"split": a.split, "n_prompts": int(len(meta)),
           "model_ids_returned": df.model.value_counts().to_dict(),
           "call_dates_utc": [str(df.started_utc.min()), str(df.started_utc.max())],
           "failed_attempts_logged": len(fails),
           "calls_needing_retry": int((df.attempts > 1).sum()),
           "unanswered_calls": int(df.response.isna().sum()),
           "input_mismatch_B_minus_C_billed": (w["in_B"] - w["in_C"]).value_counts().to_dict(),
           "per_condition": per_cond,
           "primary_B_vs_A": compare(w, "B", "A", "B (payload + cue) relative to A (payload only)"),
           "control_B_vs_C": compare(w, "B", "C", "B (payload + cue) relative to C (payload + neutral)"),
           "secondary_C_vs_A": compare(w, "C", "A", "C (payload + neutral) relative to A"),
           "noise_reference_U_rep_vs_U": compare(w, "U_rep", "U", "repeat call of U relative to U"),
           "compressors": {"P_vs_U": compare(w, "P", "U", "plain LLMLingua-2 relative to uncompressed"),
                           "S_vs_U": compare(w, "S", "U", "protected relative to uncompressed"),
                           "S_vs_P": compare(w, "S", "P", "protected relative to plain")},
           "completion_cap": {"K_vs_P": compare(w, "K", "P", "plain + 200-token cap relative to plain"),
                              "K_vs_U": compare(w, "K", "U", "plain + cap relative to uncompressed"),
                              "K_vs_S": compare(w, "K", "S", "plain + cap relative to protected")}}
    by = {}
    for key, g in list(w.groupby("task")) + list(w.groupby("cue_type")):
        by[key] = {"n": len(g), "B_vs_A_charge": ratio_change(g.cost_B.to_numpy(float), g.cost_A.to_numpy(float),
                                                              boot_idx(len(g))),
                   "B_vs_C_charge": ratio_change(g.cost_B.to_numpy(float), g.cost_C.to_numpy(float),
                                                 boot_idx(len(g))),
                   "mean_out_A_B_C": [round(float(g[f"out_{c}"].mean()), 1) for c in "ABC"],
                   "compliance_A_B_C": [None if g[f"comply_{c}"].isna().all()
                                        else round(float(g[f"comply_{c}"].mean()), 3) for c in "ABC"]}
    res["by_task_and_cue_type_descriptive"] = by
    # does plain LLMLingua-2 keep the cue's marker? (descriptive)
    sys.path.insert(0, str(ROOT.parent / "11_fresh_exam"))
    from protect import has_length_instruction
    ptext = cond[cond.condition == "P"].set_index("prompt_id").text
    w["P_keeps_marker"] = [bool(has_length_instruction(ptext[p]) or "نقاط" in ptext[p]) for p in w.index]
    res["P_by_marker_retention_descriptive"] = {
        str(k): {"n": len(g), "P_vs_U_charge": ratio_change(g.cost_P.to_numpy(float), g.cost_U.to_numpy(float),
                                                            boot_idx(len(g))),
                 "mean_out_U_P": [round(float(g.out_U.mean()), 1), round(float(g.out_P.mean()), 1)]}
        for k, g in w.groupby("P_keeps_marker")}
    (outdir / "aggregate_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1,
                                                              default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ["n_prompts", "model_ids_returned", "unanswered_calls",
                                          "input_mismatch_B_minus_C_billed"]}, ensure_ascii=False, default=str))
    print("wrote", outdir / "aggregate_results.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
