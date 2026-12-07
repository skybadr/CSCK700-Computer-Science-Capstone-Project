"""Follow-up 15c (Paper 1) - answer every candidate text, three independent repeats.

  python run_calls.py --split pilot   # 12 fresh pilot prompts, one repeat -> pilot/
  python run_calls.py --split final   # stability (200) + fresh (200), repeats 1-3 -> results/

Within one prompt and repeat, candidates with identical text share one call
(logged in data/shared_inputs.json); every repeat makes its own calls. Paper 1's
share of the approved budget is US$7 (author approval 2026-12-07), enforced
across pilot and final together. Order shuffled with a fixed seed.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from api_runner import load_jsonl, run_calls

ROOT = Path(__file__).resolve().parent
BUDGET = 7.0
REPEATS = {"pilot": [1], "final": [1, 2, 3]}


def build(split):
    cand = pd.read_csv(ROOT / "data" / "candidates.csv")
    cand = cand[cand.split == split]
    calls, shared = {}, []
    for rep in REPEATS[split]:
        for (sample, pid), g in cand.groupby(["sample", "prompt_id"]):
            by_text = {}
            for r in g.itertuples():
                by_text.setdefault(r.text, []).append(r.cand)
            for text, cands in by_text.items():
                h = hashlib.md5(text.encode("utf-8")).hexdigest()[:16]
                key = f"{sample}|{pid}|r{rep}|{h}"
                calls[key] = dict(key=key, sample=sample, prompt_id=pid, repeat=rep,
                                  candidates=cands, text_md5=h, text=text)
                if len(cands) > 1:
                    shared.append(dict(sample=sample, prompt_id=pid, repeat=rep, candidates=cands))
    return list(calls.values()), shared


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], required=True)
    a = ap.parse_args()
    calls, shared = build(a.split)
    (ROOT / "data" / f"shared_inputs_{a.split}.json").write_text(json.dumps(shared, indent=1), encoding="utf-8")
    out = ROOT / ("pilot" if a.split == "pilot" else "results")
    other = ROOT / ("results" if a.split == "pilot" else "pilot")
    spent_other = sum(r["cost_usd"] for r in load_jsonl(other / "responses.jsonl"))
    print(f"{len(calls)} calls; {len(shared)} prompt-repeats with candidates sharing an input")
    run_calls(calls, out / "responses.jsonl", out / "failures.jsonl", out / "run_log.jsonl",
              budget=BUDGET - spent_other, seed=15082026, label=f"paper1-{a.split}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
