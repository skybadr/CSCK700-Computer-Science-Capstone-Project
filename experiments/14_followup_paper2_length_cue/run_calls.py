"""Follow-up 14c (Paper 2) - send the pre-built condition texts to the model.

  python run_calls.py --split pilot    # 12 pilot prompts -> pilot/
  python run_calls.py --split final    # 120 final prompts -> results/

One call per (prompt, condition); U_rep is a separate call with the same text
as U. Call order is shuffled with a fixed seed. Paper 2's share of the
approved budget is US$3 (author approval 2026-12-07), enforced across pilot
and final together.
"""

import argparse
import json
import sys
from pathlib import Path

from api_runner import load_jsonl, run_calls

ROOT = Path(__file__).resolve().parent
BUDGET = 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], required=True)
    a = ap.parse_args()
    rows = [r for r in load_jsonl(ROOT / "data" / "conditions.jsonl") if r["split"] == a.split]
    calls = [dict(key=f"{r['prompt_id']}|{r['condition']}", prompt_id=r["prompt_id"],
                  condition=r["condition"], task=r["task"], cue_type=r["cue_type"],
                  max_completion_tokens=r["max_completion_tokens"], text=r["text"]) for r in rows]
    out = ROOT / ("pilot" if a.split == "pilot" else "results")
    other = ROOT / ("results" if a.split == "pilot" else "pilot")
    spent_other = sum(r["cost_usd"] for r in load_jsonl(other / "responses.jsonl"))
    run_calls(calls, out / "responses.jsonl", out / "failures.jsonl", out / "run_log.jsonl",
              budget=BUDGET - spent_other, seed=20261207, label=f"paper2-{a.split}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
