"""Follow-up 17d - pre-specified analysis (PROTOCOL.md section 4).

  python analyse.py --split pilot|final

Estimator as in Exp 14: total-charge change = ratio of summed charges - 1, 95% percentile
intervals from 10,000 paired bootstrap resamples of prompts (seed 2026). Output:
results/aggregate_results.json (or pilot/), results/per_call.csv.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXP14 = ROOT.parent / "14_followup_paper2_length_cue"
sys.path.insert(0, str(EXP14))
from analyse import complies, n_words, boot_idx, ratio_change, compare, ci  # noqa: E402

WORD = re.compile(r"[^\W_]+", re.UNICODE)


def lcs(a, b):
    m = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            m[i + 1][j + 1] = m[i][j] + 1 if a[i] == b[j] else max(m[i][j + 1], m[i + 1][j])
    return m[-1][-1]


def cue_retention(cue, p_text):
    cw = [w.lower() for w in WORD.findall(cue)]
    tail = [w.lower() for w in WORD.findall(p_text)][-3 * max(len(cw), 1):]
    return lcs(cw, tail) / len(cw) if cw else None


def ratio_of_ratios(n1, d1, n2, d2, idx):
    """(sum n1/sum d1) / (sum n2/sum d2) - 1, paired bootstrap."""
    est = (n1.sum() / d1.sum()) / (n2.sum() / d2.sum()) - 1
    bs = (n1[idx].sum(1) / d1[idx].sum(1)) / (n2[idx].sum(1) / d2[idx].sum(1)) - 1
    return {"pct": round(100 * float(est), 2), "ci95_pct": [round(100 * v, 2) for v in ci(bs)]}


def wide(df):
    w = df.pivot_table(index="prompt_id", columns="condition",
                       values=["cost", "in", "out", "words", "comply"], aggfunc="first", dropna=False)
    w.columns = [f"{v}_{c}" for v, c in w.columns]
    for c in ["U", "U0", "P", "A", "B"]:
        w[f"gold_{c}"] = np.nan   # QA gold matching is not measured in this follow-up
    return w


def factorial(w, label):
    n = len(w)
    idx = boot_idx(n)
    g = lambda c: w[f"cost_{c}"].to_numpy(float)
    return {"language": label, "n_prompts": n,
            "cue_effect_uncompressed_U_vs_U0": compare(w, "U", "U0", "U vs U0"),
            "cue_effect_compressed_B_vs_A": compare(w, "B", "A", "B vs A"),
            "interaction_ratio_(B/A)/(U/U0)": ratio_of_ratios(g("B"), g("A"), g("U"), g("U0"), idx),
            "compression_effect_no_cue_A_vs_U0": compare(w, "A", "U0", "A vs U0"),
            "compression_effect_with_cue_B_vs_U": compare(w, "B", "U", "B vs U"),
            "plain_compression_P_vs_U": compare(w, "P", "U", "P vs U"),
            "per_condition": {c: {"total_usd": round(float(g(c).sum()), 6),
                                  "mean_in": round(float(w[f"in_{c}"].mean()), 1),
                                  "mean_out": round(float(w[f"out_{c}"].mean()), 1),
                                  "compliance_numeric": (None if w[f"comply_{c}"].isna().all()
                                                         else round(float(w[f"comply_{c}"].mean()), 4)),
                                  "n_compliance": int(w[f"comply_{c}"].notna().sum())}
                              for c in ["U", "U0", "P", "A", "B"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], required=True)
    a = ap.parse_args()
    out = ROOT / ("pilot" if a.split == "pilot" else "results")
    conds = pd.read_json(ROOT / "data" / "conditions.jsonl", lines=True)
    conds = conds[conds.split == a.split]
    resp = pd.read_json(out / "responses.jsonl", lines=True)
    df = resp.merge(conds[["prompt_id", "lang", "condition", "cue_constraint", "cue_text", "text"]],
                    on=["prompt_id", "lang", "condition"], how="left")
    df = df.rename(columns={"prompt_tokens": "in", "completion_tokens": "out", "cost_usd": "cost"})
    df["words"] = df.response.map(n_words)
    df["comply"] = [complies(r, c if isinstance(c, dict) else None) for r, c in zip(df.response, df.cue_constraint)]
    df["comply"] = df.comply.map(lambda v: np.nan if v is None else float(v))
    df["truncated"] = df.finish_reason.eq("length")
    df.drop(columns=["text"]).to_csv(out / "per_call.csv", index=False, encoding="utf-8-sig")

    res = {"split": a.split, "model_ids_returned": df.model.value_counts().to_dict(),
           "call_dates_utc": [str(df.started_utc.min()), str(df.started_utc.max())],
           "n_calls": int(len(df)), "truncated": int(df.truncated.sum()),
           "calls_needing_retry": int((df.attempts > 1).sum()),
           "total_cost_usd": round(float(df.cost.sum()), 6)}
    W = {}
    for lang in ["ar", "en"]:
        sub = df[df.lang == lang]
        w = wide(sub).dropna(subset=[f"cost_{c}" for c in ["U", "U0", "P", "A", "B"]])
        W[lang] = w
        res[f"factorial_{lang}"] = factorial(w, lang)
        p = conds[(conds.lang == lang) & (conds.condition == "P")].set_index("prompt_id")
        ret = [cue_retention(p.loc[i, "cue_text"], p.loc[i, "text"]) for i in w.index]
        res[f"cue_retention_in_P_{lang}"] = {"mean_share_of_cue_words_kept": round(float(np.mean(ret)), 4),
                                             "share_prompts_whole_cue_kept": round(float(np.mean(np.array(ret) >= 1)), 4)}
    common = W["ar"].index.intersection(W["en"].index)
    ar, en = W["ar"].loc[common], W["en"].loc[common]
    idx = boot_idx(len(common))
    res["language_difference_(P/U)_en_over_(P/U)_ar"] = ratio_of_ratios(
        en.cost_P.to_numpy(float), en.cost_U.to_numpy(float), ar.cost_P.to_numpy(float), ar.cost_U.to_numpy(float), idx)
    res["language_difference_cue_effect_(B/A)_en_over_(B/A)_ar"] = ratio_of_ratios(
        en.cost_B.to_numpy(float), en.cost_A.to_numpy(float), ar.cost_B.to_numpy(float), ar.cost_A.to_numpy(float), idx)
    # by task (descriptive)
    task = conds.drop_duplicates("prompt_id").set_index("prompt_id").task
    res["by_task_descriptive"] = {
        lang: {t: {"P_vs_U": ratio_change(W[lang].loc[ids].cost_P.to_numpy(float), W[lang].loc[ids].cost_U.to_numpy(float), boot_idx(len(ids))),
                   "B_vs_A": ratio_change(W[lang].loc[ids].cost_B.to_numpy(float), W[lang].loc[ids].cost_A.to_numpy(float), boot_idx(len(ids))),
                   "U_vs_U0": ratio_change(W[lang].loc[ids].cost_U.to_numpy(float), W[lang].loc[ids].cost_U0.to_numpy(float), boot_idx(len(ids)))}
               for t in ["qa", "summarisation", "instruction"]
               for ids in [[i for i in W[lang].index if task[i] == t]] if ids}
        for lang in ["ar", "en"]}
    # day-to-day replication of Arabic cells against Exp 14 (descriptive)
    if a.split == "final":
        old = pd.read_csv(EXP14 / "results" / "per_call.csv", encoding="utf-8-sig")
        old = old[old.split == "final"]
        rep = {}
        for c in ["U", "P", "A", "B"]:
            o = old[old.condition == c].set_index("prompt_id").cost_usd
            n = W["ar"][f"cost_{c}"]
            ids = n.index.intersection(o.index)
            rep[c] = ratio_change(n.loc[ids].to_numpy(float), o.loc[ids].to_numpy(float), boot_idx(len(ids)))
        res["arabic_day_to_day_new_vs_exp14"] = rep
    (out / "aggregate_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str),
                                                encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith(("factorial", "by_task"))},
                     indent=1, default=str))
    for lang in ["ar", "en"]:
        f = res[f"factorial_{lang}"]
        print(lang, {k: (v["total_charge_change"] if isinstance(v, dict) and "total_charge_change" in v else v)
                     for k, v in f.items() if k not in ("per_condition", "language", "n_prompts")})
        print("   ", {c: (v["mean_out"], v["compliance_numeric"]) for c, v in f["per_condition"].items()})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
