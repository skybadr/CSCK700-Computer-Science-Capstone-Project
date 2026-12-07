# Follow-up 15 (Paper 1): label stability and selector transfer

A separate follow-up to the selector paper. It measures how stable the best-balance labels are across three
independent repeats of the same calls (a stratified 200-prompt sample of the original exam), and tests
frozen APCS-v2 against fixed LLMLingua-2 at 0.5, the development-derived category lookup and no compression
on 200 fresh prompts built with template families absent from selector development. Original experiments,
splits, stored responses and selectors are untouched.

| File | Purpose |
|---|---|
| `PROTOCOL.md` | Dated protocol (saved before the final run) |
| `build_samples.py` | Draws the stability sample and builds the fresh set (provenance, overlap checks) |
| `prepare.py` | Candidate texts, fresh-set compression and features, frozen policy decisions |
| `api_runner.py` | Call runner (identical copy of the Exp 14 runner) |
| `run_calls.py` | Sends the pilot or final calls (three repeats) |
| `analyse.py` | Pre-specified analysis |
| `data/` | Samples, candidates, features, decisions, shared-input log |
| `results/` | Final responses, run log, per-candidate table, `aggregate_results.json`, reports |
| `pilot/` | Pilot responses and mechanics check (excluded from results) |
| `FINDINGS.md` | Results |

Reproduce (project virtual environment, `OPENAI_API_KEY` set in the environment, project root on
`PYTHONPATH` for the `apcs` package):

```
python build_samples.py
python prepare.py
python run_calls.py --split pilot
python run_calls.py --split final
python analyse.py --split final
```
