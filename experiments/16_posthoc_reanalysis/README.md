# Exp 16: post hoc re-analyses (2026-12-08)

Exp 16 makes no new API calls. It re-analyses the stored data of Exp 10–15 and builds a text release of the benchmark. It does not change any original data, split, stored response or frozen selector. Every analysis here is post hoc.

| File | Purpose |
|---|---|
| `build_text_release.py` | Builds `release_text/` and `release_text.zip` at the project root: the benchmark with prompt text where licences allow |
| `paper2_reference_contrasts.py` | Compares every Exp 14 condition with the uncompressed call U, using the Exp 14 estimator |
| `paper1_tradeoff.py` | Regret, matched compression on the exam, no-creative intervals, and a learned predict-then-select baseline |
| `results/` | `paper1_tradeoff.json`, `paper2_reference_contrasts.json` |
| `FINDINGS.md` | Results |

To reproduce, run from the project root with the project virtual environment:

```
python experiments/16_posthoc_reanalysis/build_text_release.py
python experiments/16_posthoc_reanalysis/paper2_reference_contrasts.py
python experiments/16_posthoc_reanalysis/paper1_tradeoff.py
```
