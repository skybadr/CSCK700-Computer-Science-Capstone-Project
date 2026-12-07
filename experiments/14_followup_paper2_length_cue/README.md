# Follow-up 14 (Paper 2): isolating the length cue

A separate follow-up to the cost paper. It holds one LLMLingua-2 payload fixed per prompt and varies only the
final cue sentence: none (A), the original Arabic length cue (B), or a token-matched neutral phrase (C). It
also compares the uncompressed prompt, plain LLMLingua-2, whole-segment protection and a 200-token completion
cap on the same prompts. Original experiments, splits, stored responses and selectors are untouched.

| File | Purpose |
|---|---|
| `PROTOCOL.md` | Dated protocol (saved before the final run): sample, exclusions, conditions, comparisons, analysis, stopping rule |
| `build_set.py` | Builds the 120 + 12 pilot prompt set from unused, permitted, locally cached records |
| `prepare_conditions.py` | Builds all eight condition texts and the integrity checks before any call |
| `api_runner.py` | Call runner: logging, retries, failures, budget guard |
| `run_calls.py` | Sends the pilot or final calls |
| `analyse.py` | Pre-specified analysis (paired bootstrap over prompts) |
| `data/length_cue_set.json` | The prompt set with provenance, licence label and cue metadata |
| `data/conditions.jsonl` | Every condition text sent |
| `results/` | Final responses, run log, per-call table, `aggregate_results.json`, build and condition checks |
| `pilot/` | Pilot responses and mechanics check (excluded from all results) |
| `FINDINGS.md` | Results |

Reproduce (project virtual environment, `OPENAI_API_KEY` set in the environment):

```
python build_set.py
python prepare_conditions.py
python run_calls.py --split pilot
python run_calls.py --split final
python analyse.py --split final
```

`run_calls.py` resumes from the checkpoint, so re-running it makes no new calls once all are recorded.
