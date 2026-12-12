"""Exp 16b (post hoc) - cost contrasts against uncompressed calls.

The pre-specified Exp 14 contrast (B, payload + cue, vs
A, payload alone) uses a cue-free payload that costs far more than an ordinary
uncompressed call. This script re-reads the saved Exp 14 calls (no new API
calls) and reports every condition against U (uncompressed task + cue), with the
same estimator and bootstrap as Exp 14 (ratio of summed charges, 10,000 paired
prompt resamples, seed 2026), plus absolute per-condition rates.

Output: results/paper2_reference_contrasts.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXP14 = ROOT.parent / "14_followup_paper2_length_cue"
sys.path.insert(0, str(EXP14))
from analyse import compare, ratio_change, boot_idx  # noqa: E402  (same estimator as Exp 14)

CONDS = ["U", "U_rep", "P", "K", "S", "B", "A", "C"]
LABEL = {"U": "uncompressed task + cue", "U_rep": "independent repeat of U",
         "P": "plain LLMLingua-2 (task + cue)", "K": "plain + 200-token cap",
         "S": "whole-segment protection", "B": "compressed task + restored cue",
         "A": "compressed task, cue removed", "C": "compressed task + token-matched neutral phrase"}


def main():
    pc = pd.read_csv(EXP14 / "results" / "per_call.csv", encoding="utf-8-sig")
    pc = pc[pc.split == "final"].copy()
    pc = pc.rename(columns={"prompt_tokens": "in", "completion_tokens": "out", "cost_usd": "cost"})
    for c in ["comply", "gold", "below_tau", "truncated"]:
        pc[c] = pc[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)
    w = pc.pivot_table(index="prompt_id", columns="condition",
                       values=["cost", "in", "out", "words", "f1", "below_tau", "gold", "comply"],
                       aggfunc="first")
    w.columns = [f"{v}_{c}" for v, c in w.columns]
    meta = pc.drop_duplicates("prompt_id").set_index("prompt_id")[["task", "cue_type"]]
    w = w.join(meta)

    res = {"note": "Post hoc re-analysis of saved Exp 14 calls; no new API calls.",
           "estimator": "ratio of summed charges; 10,000 paired prompt resamples, seed 2026",
           "n_prompts": int(len(w)), "conditions": LABEL, "per_condition_absolute": {}, "vs_U": {}}
    for c in CONDS:
        s = pc[pc.condition == c]
        res["per_condition_absolute"][c] = {
            "total_usd": round(float(s.cost.sum()), 6),
            "mean_billed_input": round(float(s["in"].mean()), 1),
            "mean_output": round(float(s.out.mean()), 1),
            "median_output": float(s.out.median()),
            "truncated": int(s.truncated.sum()),
            "compliance_rate_numeric_cues": round(float(s.comply.mean()), 4),
            "n_compliance": int(s.comply.notna().sum()),
            "qa_gold_match": round(float(s.gold.mean()), 4), "n_qa": int(s.gold.notna().sum()),
            "mean_f1_vs_U": None if s.f1.isna().all() else round(float(s.f1.mean()), 4),
            "below_tau": None if s.below_tau.isna().all() else round(float(s.below_tau.mean()), 4)}
        if c != "U":
            res["vs_U"][c] = compare(w, c, "U", f"{c} ({LABEL[c]}) relative to U")
    # policy-level contrasts
    res["S_vs_P"] = compare(w, "S", "P", "protected relative to plain")
    res["B_vs_A_preregistered"] = compare(w, "B", "A", "pre-specified primary")
    res["B_vs_C_control"] = compare(w, "B", "C", "pre-specified control")
    # B vs U by task (descriptive)
    res["B_vs_U_by_task"] = {t: ratio_change(g.cost_B.to_numpy(float), g.cost_U.to_numpy(float),
                                             boot_idx(len(g))) for t, g in w.groupby("task")}
    res["S_vs_U_by_task"] = {t: ratio_change(g.cost_S.to_numpy(float), g.cost_U.to_numpy(float),
                                             boot_idx(len(g))) for t, g in w.groupby("task")}
    # cue retention under plain compression, from the saved Exp 14 aggregate
    agg = json.loads((EXP14 / "results" / "aggregate_results.json").read_text(encoding="utf-8"))
    res["P_by_marker_retention_from_exp14"] = agg["P_by_marker_retention_descriptive"]
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "paper2_reference_contrasts.json").write_text(json.dumps(res, indent=1, ensure_ascii=False,
                                                                    default=str), encoding="utf-8")
    for c, v in res["vs_U"].items():
        print(f"{c:6s} vs U: charge {v['total_charge_change']} | out {v['output_tokens']['mean_x']} vs "
              f"{v['output_tokens']['mean_y']} | gold {v.get('gold', {}).get('rate_x')} | "
              f"comply {v.get('comply', {}).get('rate_x')} | f1 {v.get('f1', {}).get('mean_x')}")
    print("S vs P", res["S_vs_P"]["total_charge_change"])
    print("B vs U by task", res["B_vs_U_by_task"])
    print("S vs U by task", res["S_vs_U_by_task"])
    print(json.dumps(res["per_condition_absolute"], indent=0)[:2500])
    print(res["P_by_marker_retention_from_exp14"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
