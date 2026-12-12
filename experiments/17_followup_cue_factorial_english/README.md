# Follow-up 17 (Paper 2): cue × compression factorial and English control

This study crosses compression of the task segment with the length cue on Exp 14's 120 prompts. It also repeats all five conditions on English machine translations. Exp 14 data are reused read-only.

| File | Purpose |
|---|---|
| `PROTOCOL.md` | Dated protocol, saved before any call |
| `translate.py` | Arabic → English translation of task and cue by the answering model |
| `prepare.py` | Condition texts U, U0, P, A and B for both languages |
| `run_calls.py` | Pilot and final calls, with a hard budget of US$0.40 |
| `analyse.py` | Pre-specified analysis; reuses the Exp 14 estimator and compliance counters |
| `api_runner.py` | Identical copy of the Exp 14 runner |
| `data/` | Translations, translation call log, conditions, prepare report |
| `results/`, `pilot/` | Responses, run logs, per-call table, `aggregate_results.json` |
| `FINDINGS.md` | Results |

To reproduce, set `OPENAI_API_KEY` in the environment and run with the project virtual environment:

```
python translate.py --split pilot
python translate.py --split final
python prepare.py
python run_calls.py --split pilot
python analyse.py --split pilot
python run_calls.py --split final
python analyse.py --split final
```
