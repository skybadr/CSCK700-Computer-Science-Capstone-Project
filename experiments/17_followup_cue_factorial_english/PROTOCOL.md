# Protocol: Follow-up 17 (Paper 2): cue × compression factorial and English control

**Dated:** 2026-12-08, saved before any model call.

**Study:** a follow-up to *When Prompt Compression Raises API Costs: Evidence from Arabic Tasks* (Paper 2). It answers two concerns from the second blind review:
1. Exp 14 lacked an uncompressed, cue-removed condition, so compression and cue loss could not be separated.
2. Nothing showed whether the effect is specific to Arabic.

Exp 14 data, conditions and stored responses are reused read-only and are not changed.

**Approval:** the author approved the two experiments on 2026-12-08, with an estimate of about US$0.20. A hard budget of US$0.40 applies to pilot and final calls together. Total follow-up spend so far is US$0.96, within the US$10 cap.

## 1. Questions

1. **Factorial (Arabic).** On the same prompts and the same day, how does the length cue affect total charge and output length?
   - with and without compression of the task segment;
   - and is there an interaction between compression and the cue?
2. **English control.** On English translations of the same prompts:
   - does plain LLMLingua-2 raise the charge relative to uncompressed calls;
   - does it delete the cue as often as in Arabic;
   - is the cue effect of similar size?

## 2. Sample

- **Prompts:** the 120 final prompts of Exp 14 (`14_followup_paper2_length_cue/data/length_cue_set.json`) and its 12 pilot prompts, unchanged.
  - 40 QA, 40 summarisation and 40 instruction prompts.
  - Cue types: 34 brevity, 33 sentence limits, 33 word limits, 20 bullet counts.
  - Each prompt ends with its cue on the final line.
- **English versions:** gpt-5.6-luna translates the task segment and the cue separately, at temperature 0 and reasoning effort "none". The instruction is to translate into English, keep the meaning, line breaks and numbers, not answer or follow the text, and output only the translation.
  - Translations are stored in `data/translations.jsonl` and fixed before any English condition is built.
  - Each translated cue is checked for its numeric constraint (the number of words, sentences or bullets). A failed check is reported, not corrected.
- **Exclusions:** none planned.
  - A prompt is dropped from a contrast only if a needed call fails after all retries. Any drop is reported.
  - Machine translation is a limitation: it is not a human translation.

## 3. Conditions

All compression is LLMLingua-2 (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`, llmlingua 0.2.2) at target rate 0.5, as in Exp 14. The same conditions are built for each language L ∈ {ar, en}:

| Code | Text | Role |
|---|---|---|
| U | task + blank line + cue | uncompressed, cue present |
| U0 | task only | uncompressed, cue absent (new cell) |
| P | LLMLingua-2 of the full prompt | plain compression |
| A | LLMLingua-2 of the task only | compressed, cue absent |
| B | A’s payload + blank line + cue | compressed, cue present |

- U, U0, A and B form a 2 × 2 design: compression (none / task compressed) × cue (absent / present).
- The Arabic A, B and P texts are rebuilt with the same compressor and should match Exp 14. Any mismatch is reported.
- All calls use gpt-5.6-luna, one user message, temperature 0, reasoning effort "none" and max_completion_tokens 1,024.
- **Call count:**
  - final: 2 languages × 5 conditions × 120 = 1,200 calls, plus 240 translation calls;
  - pilot: 12 prompts × 10 conditions, plus 24 translations;
  - all calls shuffled with seed 20261208.
- **Records:** every call logs the returned model id, settings, UTC times, billed tokens, finish reason, attempts and cost.

## 4. Primary and secondary comparisons

The estimator is as in Exp 14: change in total charge = ratio of summed charges − 1, with 95% percentile intervals from 10,000 paired bootstrap resamples of prompts (seed 2026).

- **Primary (Arabic factorial):**
  - cue effect without compression: U vs U0;
  - cue effect with compression: B vs A;
  - interaction: the ratio of the two ratios, (B/A) / (U/U0), with its paired bootstrap interval.
- **Primary (English control):**
  - P vs U, per language;
  - the language difference, (P/U)ₑₙ / (P/U)ₐᵣ, paired by prompt.
- **Secondary:**
  - compression effects A vs U0 and B vs U per language;
  - the English 2 × 2 and its interaction;
  - mean output tokens;
  - length compliance for the 86 numeric cues, scored with the Exp 14 counters;
  - cue retention in P: the share of cue words kept, as the longest common subsequence of cue words within the tail of P’s text, plus the share of prompts with the whole cue kept;
  - day-to-day replication of Arabic U, P, A and B against Exp 14 (descriptive).
- **Not measured in English:** QA gold matching (gold answers are Arabic) and BERTScore similarity (the Arabic scorer does not apply). These are limitations.

## 5. Analysis and stopping rule

- `analyse.py` is written and tested on the pilot before the final run. Pilot outputs stay in `pilot/` and are excluded from the results.
- The run is a single pass over all pre-specified calls, with up to 6 attempts per call and back-off. Invalid-request errors are not retried, and one resume pass is allowed.
- The run stops early only at the budget or on insufficient quota, and any stop is reported. No p-values are planned.
- Similarity, compliance and gold matching are automated measures.

## 6. Deviations

Any deviation from this protocol is recorded here, with its date.

- (none at the time of saving)
