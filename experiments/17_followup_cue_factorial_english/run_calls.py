"""Follow-up 17c - send the condition texts (both languages) to the model.

  python run_calls.py --split pilot   # -> pilot/
  python run_calls.py --split final   # -> results/

Hard budget US$0.40 across translations, pilot and final (author approval 2026-12-08).
"""

import argparse
import sys
from pathlib import Path

from api_runner import load_jsonl, run_calls

ROOT = Path(__file__).resolve().parent
BUDGET = 0.40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], required=True)
    a = ap.parse_args()
    rows = [r for r in load_jsonl(ROOT / "data" / "conditions.jsonl") if r["split"] == a.split]
    calls = [dict(key=f"{r['prompt_id']}|{r['lang']}|{r['condition']}", prompt_id=r["prompt_id"],
                  lang=r["lang"], condition=r["condition"], task=r["task"], cue_type=r["cue_type"],
                  max_completion_tokens=r["max_completion_tokens"], text=r["text"]) for r in rows]
    out = ROOT / ("pilot" if a.split == "pilot" else "results")
    others = [ROOT / "data" / "translation_calls.jsonl",
              ROOT / ("results" if a.split == "pilot" else "pilot") / "responses.jsonl"]
    spent_other = sum(float(r["cost_usd"]) for f in others for r in load_jsonl(f))
    run_calls(calls, out / "responses.jsonl", out / "failures.jsonl", out / "run_log.jsonl",
              budget=BUDGET - spent_other, seed=20261208, label=f"exp17-{a.split}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
