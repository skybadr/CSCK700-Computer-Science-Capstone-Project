# Protocol: Follow-up 14 (Paper 2) — isolating the length cue

**Dated:** 2026-12-07, saved before any final-sample model call.
**Study:** follow-up to *Fewer Input Tokens, a Bigger Bill* (Paper 2). It is separate from the original
experiments (Exp 10, 11, 13) and from the Paper 1 follow-up (Exp 15). No original data, split, stored
response or frozen selector is changed.

## 1. Question

In Exp 10/11 the answer grew when LLMLingua-2 deleted an explicit length instruction, but the comparison was
observational and the protected variant kept whole sentences, so the instruction was not isolated from the
task wording around it. This follow-up holds one compressed payload fixed and varies only the final cue
sentence.

## 2. Sample

- **Set:** `data/length_cue_set.json`, built by `build_set.py` (seed 1207) on 2026-12-07 and fixed before
  any final-sample output was seen. 120 final prompts: 40 QA, 40 summarisation, 40 instruction. A separate
  12-prompt pilot set (4 per task) was drawn after the final sample.
- **Sources** (locally cached; permitted for this study): TyDi QA GoldP Arabic (Apache 2.0; gold answers
  kept), XL-Sum Arabic (CC BY-NC-SA 4.0), CIDAR (Apache 2.0; research-purpose wording) and Aya Arabic MSA
  records (Apache 2.0). EASC and ARCD are not used because their terms are unresolved.
- **Distinctness from AraPromptBench v3:** no record id used by v2 or the exam; no QA passage used by v3;
  one question per passage; no normalised-text duplicate of any v1 pilot, v2, exam or probe prompt; no
  shared 12-word content stretch with those prompts (template wording excluded). The Paper 1 follow-up set
  (Exp 15) will exclude every record used here.
- **Other exclusions:** source text that already contains a length or format cue word (so condition A has no
  explicit cue); Arabic-letter share below 0.8; task segment outside 60–600 cl100k tokens; instruction
  records that ask for diacritisation (the answer must copy the whole input).
- **Structure:** each prompt = task segment + blank line + one cue sentence (final line).
- **Cue types** (final sample): brevity 34, sentence count 33, word limit 33, bullet count 20.
  QA: brevity / one sentence / ≤20 words. Summarisation and instruction: brevity / two or three sentences /
  ≤40 or ≤50 words / three points. Brevity has no objective measure; the other three types do.

## 3. Conditions (texts built by `prepare_conditions.py` before any call)

All compression uses LLMLingua-2 (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`, llmlingua 0.2.2) at
target rate **0.5**, fixed in advance.

| Code | Text sent | Completion limit |
|---|---|---|
| U | original prompt (task + cue) | 1,024 |
| U_rep | same text as U, separate call (noise reference) | 1,024 |
| P | plain LLMLingua-2 of the full prompt | 1,024 |
| S | whole-segment protection of the full prompt (frozen `11_fresh_exam/protect.py`, unchanged) | 1,024 |
| K | P's text with a completion cap | **200** |
| A | payload = LLMLingua-2 of the task segment only (cue removed) | 1,024 |
| B | the same payload + blank line + the original cue | 1,024 |
| C | the same payload + blank line + a neutral phrase | 1,024 |

- **Neutral phrases** (thanks/greetings; no length, format or content request): chosen per prompt from a
  fixed ordered list to match the cue's token count on o200k_base. Billed input equals o200k_base + 6 on all
  1,000 stored v2 prompts (Exp 13), and this held for all 96 pilot calls. Pre-call check: B and C differ by
  0 o200k tokens for all 132 prompts.
- **Cap value:** 200 tokens, fixed from original data only: the 90th percentile of uncompressed answer length
  on the 180 exam prompts with a length instruction was 195 tokens (Exp 11), rounded up.
- **Integrity checks (all 132 prompts):** payload identical across A, B and C; no cue word in A (the QA
  template label "الفقرة", 'the paragraph', is not a cue); protect.py's markers detect the cue in 110 prompts
  (all except the bullet type, whose word "نقاط" is not among the frozen markers), so S equals P for the 22
  bullet prompts. Protection is evaluated as published, and coverage is reported.

## 4. Model and settings

gpt-5.6-luna (the original answering model, still served), one user message, temperature 0, reasoning
effort "none", max_completion_tokens 1,024 (200 for K). Prices US$0.20 / US$1.20 per 1M input/output tokens
(OpenAI pricing page, checked 2026-12-07; unchanged from the original study). Every call records the
returned model id, settings, UTC times, billed input/output tokens, cached and reasoning tokens, finish
reason, attempts and cost (`api_runner.py`). Credentials come only from the `OPENAI_API_KEY` environment
variable.

## 5. Calls, order, budget and stopping rule

- One call per prompt × condition: 120 × 8 = 960 final calls (pilot: 12 × 8 = 96, done 2026-12-07,
  US$0.011). Call order is shuffled with seed 20261207.
- **Estimate:** about US$0.19 for the final run (about US$1.20 if every answer reached its limit).
  **Approved budget:** US$3 for Paper 2 (author approval 2026-12-07, part of US$10 for both follow-ups),
  enforced across pilot and final.
- **Stopping rule:** a single pass over all 960 pre-specified calls. Each call is retried up to 6 attempts
  with exponential back-off; non-retryable request errors are not retried. One resume pass may be run for
  calls still missing; no further calls are made. No outcome-dependent stopping. The run stops early only if
  the budget is reached or the account reports insufficient quota, and any such stop is reported.

## 6. Outcomes and analysis (`analyse.py`, written and tested on the pilot before the final run)

- **Primary comparison:** B vs A. **Control comparison (separate):** B vs C. C vs A is reported as secondary.
- **Separate comparisons:** compressors (P vs U, S vs U, S vs P) and the completion cap (K vs P; K vs U and
  K vs S as context).
- **Measures per comparison:** billed input tokens (sums, paired mean difference), billed output tokens (means,
  change in total, paired mean difference), output words, and **percentage change in the total charge from
  summed costs**, sum(cost X) / sum(cost Y) − 1, with cost = input × 0.20/M + output × 1.20/M.
- **Intervals:** 95% percentile intervals from 10,000 paired bootstrap resamples of prompts (seed 2026).
- **Automated quality measures:** BERTScore F1 against the U answer (AraBERT v02, layer 9, raw text, as in
  the original study) and the share below τ = 0.65; U_rep vs U gives the repeat-call reference. QA
  gold-answer matching (whole-word containment after normalisation, original `qa_metrics.py`) for the 40 QA
  prompts. Length compliance for measurable cues: words ≤ limit; sentences ≤ N (split at . ! ? ؟ … and line
  breaks); exactly N list items for the bullet type. Compliance is measured in every condition against the
  prompt's own cue, so for A, C, P and K it asks whether the answer meets the constraint anyway. Brevity cues
  are excluded from compliance.
- **Descriptive breakdowns:** by task and by cue type; P split by whether its text kept the cue's marker.
- **Missing data:** truncated answers are kept. A comparison uses the prompts answered in both conditions;
  any prompt lost is reported.
- No hypothesis-test p-values are planned; inference rests on the intervals. Breakdowns are exploratory.

## 7. Pilot

The 12 pilot prompts were run under all eight conditions to check the pipeline (parsing, token matching,
cap behaviour, analysis code). All 96 calls returned `gpt-5.6-luna`; billed input − o200k = 6 for every call;
B and C had identical billed input on all 12 prompts; one K answer was truncated at the cap. The design,
cap, rate, neutral list and analysis were not changed after the pilot. Pilot outputs are kept in `pilot/`
and are excluded from every reported result.

## 8. Deviations

Any deviation from this protocol is recorded here with its date.

- (none at the time of saving)
