# Protocol: Follow-up 15 (Paper 1) — label stability and selector transfer

**Dated:** 2026-12-07, saved before any final-sample model call.
**Study:** follow-up to *Design and Evaluation of an Arabic-Aware Prompt Compression Selector* (Paper 1).
It is separate from the original experiments (Exp 10, 11, 13) and from the Paper 2 follow-up (Exp 14). No
original data, split, stored response or frozen selector is changed; APCS-v2 is used exactly as frozen in
`11_fresh_exam/results/selectors/apcs_v2.json`.

## 1. Questions

1. **Label stability:** how often does the best-balance label of a prompt stay the same across independent
   repeats of the same four calls, and which labels switch?
2. **Selector transfer:** on prompts from template families absent from selector development, does frozen
   APCS-v2 agree with the labels more often than fixed LLMLingua-2 at 0.5 or the development-derived category
   lookup, and at what cost in threshold failures, compression and billed cost?

## 2. Samples (fixed by `build_samples.py`, seed 1508, before any call)

- **Stability sample** (`data/stability_sample.json`): 200 prompts from the original 400-prompt exam, 50 per
  category, allocated across length bands in proportion to the exam's band mix (largest remainder).
  Instruction 25 short / 18 medium / 7 long; summarisation 11 / 21 / 18; QA 11 / 19 / 20; creative
  14 / 24 / 12. The stored Exp 11 compressions are reused unchanged.
- **Fresh transfer set** (`data/fresh_set.json`): 200 final prompts (50 per category, exam band proportions)
  plus a 12-prompt pilot (3 per category), all built with **new template families** over unused, permitted,
  locally cached records:
  - QA: TyDi QA GoldP Arabic passages (Apache 2.0), 3 new QA templates; gold answers kept.
  - Summarisation: XL-Sum Arabic (CC BY-NC-SA 4.0), 3 new summary templates.
  - Instruction: XL-Sum Arabic, 4 new templated text tasks (write questions, extract entities, simplify,
    propose headlines).
  - Creative: XL-Sum Arabic, 3 new creative templates seeded by a news excerpt.
- **Fresh material unavailable:** no cached source of fresh *standalone* Arabic user instructions exists
  (CIDAR and Aya were used in development), and no sourced creative-writing prompts exist (all v1–v3 creative
  prompts are synthetic). Instruction and creative items are therefore templated tasks over news text and
  differ in form from the development prompts in those categories. EASC and ARCD are not used (terms
  unresolved).
- **Overlap checks:** every record id, QA passage, normalised prompt text and 12-word content stretch used by
  v1, v2, the exam, the probe pool or the Paper 2 follow-up set is excluded (template wording excepted); one
  prompt per source record; Arabic-letter share ≥ 0.8. Provenance (source, id, licence label, template id,
  truncation) is stored per prompt.

## 3. Candidates, policies and labels

- **Candidates (original order):** noop@1.0, llmlingua2@0.7, llmlingua2@0.5, llmlingua2@0.3. Fresh-set
  compressions use the same LLMLingua-2 model and call as Exp 11 (`prepare.py`); TCR is measured in cl100k
  tokens as in the original study.
- **Policies (decided before any call, `data/decisions.csv`):** frozen APCS-v2 (features computed with the
  Exp 11 definitions); fixed LLMLingua-2 at 0.5; the development-derived category lookup from Exp 13 Q
  (instruction 0.3, summarisation 0.3, QA 0.5, creative 0.7); no compression.
- **Labels:** best balance, derived **separately for each repeat** with the original rule: AraBERT v02
  BERTScore F1 (layer 9, raw text) of each candidate's answer against the **same repeat's** uncompressed
  answer; acceptable if F1 ≥ τ = 0.65 (noop = 1.0); label = acceptable candidate with the highest TCR, first
  in candidate order on ties; noop if none is acceptable.

## 4. Calls

- Model and settings as in the original study: gpt-5.6-luna, one user message, temperature 0, reasoning
  effort "none", max_completion_tokens 1,024. Every call records the returned model id, settings, UTC times,
  billed input/output tokens, cached and reasoning tokens, finish reason, attempts and cost.
- **Three independent repeats** for both samples: every repeat makes its own calls. Within one prompt and
  repeat, candidates with identical text share one call, and this is logged (`data/shared_inputs_final.json`).
- Final calls: (200 + 200) × 4 × 3 ≈ 4,800, order shuffled with seed 15082026. Pilot: 12 fresh pilot prompts ×
  4 candidates × 1 repeat = 48 calls (done 2026-12-07, US$0.008).
- **Estimate:** about US$0.85 for the final run (about US$6.10 if every answer reached 1,024 tokens).
  **Approved budget:** US$7 for Paper 1 (author approval 2026-12-07, part of US$10 for both follow-ups),
  enforced across pilot and final.
- **Stopping rule:** a single pass over all pre-specified calls; up to 6 attempts per call with back-off;
  non-retryable request errors are not retried; one resume pass may be run for missing calls; nothing else.
  The run stops early only at the budget or on insufficient quota, and any stop is reported.

## 5. Analysis (`analyse.py`, written and tested on the pilot and on synthetic labels before the final run)

- **Stability (both samples):** share of prompts whose three labels all agree (95% CI, prompt bootstrap);
  pairwise agreement; Fleiss' kappa; label sets among non-unanimous prompts; pairwise switches; by category.
  Context: F1 between uncompressed answers across repeats. Stability sample only: agreement of the repeat
  labels with the original Exp 11 exam label.
- **Policies (fresh set primary; stability sample secondary):** per prompt and repeat, label agreement,
  below τ (chosen answer's F1 < 0.65), achieved compression (TCR of the chosen text), billed cost of the
  chosen call (total charge change vs no compression from summed costs) and QA gold match (original
  `qa_metrics.contains`). Compression and threshold failures are reported side by side.
- **Paired comparisons:** APCS-v2 vs fixed 0.5 and APCS-v2 vs category lookup (APCS-v2 vs no compression as
  context): differences in label agreement, below τ, TCR, QA gold match and cost, with 95% intervals from
  10,000 bootstrap resamples of prompts, each prompt keeping all its repeats together (seed 2026).
- Per-category results are descriptive. No p-values are planned. Prompts lacking a complete set of answers
  in a repeat are dropped from that sample's analysis and reported.
- Similarity, gold-answer matching and labels are automated measures.

## 6. Pilot

The 12 pilot prompts were run once (48 calls, all `gpt-5.6-luna`, no failures) to check calling, scoring,
labelling and policy evaluation. The samples, candidates, policies and analysis were not changed after the
pilot. Pilot outputs are kept in `pilot/` and excluded from all reported results.

## 7. Deviations

Any deviation from this protocol is recorded here with its date.

- (none at the time of saving)
- 2026-12-07, after the final run (correction of a protocol statement, no change to the design): section 4
  originally said the one prompt with identical candidate texts was in the fresh set. It is stability prompt
  `exam-inst-093`, whose stored LLMLingua-2 compressions at 0.5 and 0.3 are identical; those two candidates
  shared one call in each of the three repeats (3 shared prompt-repeats, so 4,797 final calls instead of
  4,800).
- 2026-12-07, after the final run (code fix, no change to the specified analysis): `analyse.py` failed when
  comparing repeat labels with the original exam labels because pandas returned an Arrow-backed string
  array; the comparison now converts both sides to plain object arrays. No other analysis code changed.
