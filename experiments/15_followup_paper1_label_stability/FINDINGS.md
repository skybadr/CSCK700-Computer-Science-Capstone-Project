# Findings: Follow-up 15 (Paper 1) — label stability and selector transfer

Run on 2026-12-07 under `PROTOCOL.md` (saved before the final run; two dated post-run notes in section 7, a
corrected statement about which prompt shared an input and a code fix, neither changing the design). All
numbers come from `results/aggregate_results.json`. Labels, similarity and QA gold-answer matching are
automated measures. Intervals are 95% paired bootstrap intervals over prompts, with each prompt's three
repeats kept together.

## Run record

| Item | Value |
|---|---|
| Model returned | `gpt-5.6-luna` on all 4,797 final and 48 pilot calls (original model and settings) |
| Settings | temperature 0, reasoning effort "none", one user message, max_completion_tokens 1,024 |
| Final calls | 4,797 on 2026-12-07, 16:35–16:59 UTC: (200 + 200 prompts) × 4 candidates × 3 repeats, minus 3 calls where two candidates shared an identical input |
| Shared inputs | stability prompt `exam-inst-093`: LLMLingua-2 at 0.5 and 0.3 give identical text, so they shared one call in each repeat |
| Failures / retries | 0 / 0; no prompt dropped |
| Truncation | 6 answers reached 1,024 tokens; all retained |
| Cost | final US$0.8158 (stability US$0.4049, fresh US$0.4109), pilot US$0.0079, total US$0.8237 (budget US$7) |

## 1. Label stability

| Measure | Stability sample (exam, n = 200) | Fresh set (n = 200) |
|---|--:|--:|
| All three repeat labels agree | **66.5% [60.0, 73.0]** | **66.5% [60.0, 73.0]** |
| Pairwise agreement (r1–r2, r1–r3, r2–r3) | 80.5%, 76.0%, 75.5% | 81.0%, 75.0%, 75.0% |
| Fleiss' kappa (4 labels) | 0.68 | 0.69 |
| All agree: instruction / summarisation / QA / creative | 80% / 84% / 66% / 36% | 70% / 76% / 76% / 44% |
| Uncompressed answers across repeats: mean F1, below τ, identical text | 0.887, 1.7%, 32.7% | 0.873, 3.3%, 31.7% |

**Which labels switch.** Most switches were between adjacent candidates. On the stability sample, pairwise
switches (across the three repeat pairs) were 0.5 ↔ 0.3 (50), 0.7 ↔ 0.5 (42), none ↔ 0.7 (26), none ↔ 0.5
(8), 0.7 ↔ 0.3 (8) and none ↔ 0.3 (2). On the fresh set: none ↔ 0.7 (49), 0.7 ↔ 0.5 (37), 0.5 ↔ 0.3 (27),
0.7 ↔ 0.3 (12), none ↔ 0.5 (10), none ↔ 0.3 (3). Only 2 and 4 prompts respectively took three different
labels.

**Against the original exam labels** (stability sample): 77.8% of the new repeat labels equalled the label
derived from the stored Exp 11 answers, and 62.0% of prompts had all three new labels equal to it.

About a third of prompts change label when the same calls are repeated, most often to a neighbouring rate,
and creative prompts are the least stable. A single run's labels therefore carry substantial noise: because
two repeats give the same label only 75–81% of the time, even a selector that always picked a prompt's most
common label could not reach full agreement with labels from a single run, and differences of a few points
between selectors are hard to resolve.

## 2. Selector transfer (fresh set, primary)

| Policy | Label agreement | Below τ | Mean TCR | Total charge vs no compression | QA gold match (n = 50) |
|---|--:|--:|--:|--:|--:|
| APCS-v2 (frozen) | 44.5% [38.5, 50.5] | 38.2% [32.2, 44.2] | 0.457 [0.433, 0.480] | +3.3% [−3.0, +9.9] | 44.7% [31.3, 58.0] |
| Fixed LLMLingua-2 @ 0.5 | 34.2% [28.2, 40.3] | 46.5% [40.2, 52.8] | 0.505 [0.501, 0.508] | −8.5% [−15.0, −1.0] | 42.7% [29.3, 56.0] |
| Category lookup | 32.2% [26.7, 37.8] | 58.0% [51.8, 64.0] | 0.559 [0.535, 0.582] | +14.6% [+7.3, +22.9] | 42.7% [29.3, 56.0] |
| No compression | 20.3% [15.5, 25.3] | 0% | 0 | 0% | 55.3% [41.3, 68.7] |

| Paired difference | APCS-v2 − fixed 0.5 | APCS-v2 − category lookup |
|---|--:|--:|
| Label agreement | **+10.3 points [4.2, 16.5]** | **+12.3 points [5.5, 19.0]** |
| Below τ | −8.3 points [−13.3, −3.5] | −19.8 points [−25.7, −14.2] |
| Mean TCR | −0.048 [−0.072, −0.025] | −0.102 [−0.121, −0.084] |
| Total charge, APCS-v2 relative to comparator | +12.9% [+6.8, +19.2] | −9.9% [−14.7, −5.1] |
| QA gold match | +2.0 points [0.0, +6.0] (inconclusive) | +2.0 points [0.0, +6.0] (inconclusive) |

On prompts from template families absent from development, frozen APCS-v2 agreed with the labels more often
than either comparator and left fewer answers below τ. It did so by compressing less than both, so the
trade-off is visible: about 5 TCR points less than fixed 0.5 for 8 fewer threshold failures per 100 answers,
and about 10 TCR points less than the lookup for 20 fewer. Fixed 0.5 was the only policy whose total charge
fell (−8.5%); APCS-v2 cost 12.9% more than fixed 0.5 but 9.9% less than the lookup. QA gold matching did not
separate the policies, and every compressing policy matched fewer gold answers than no compression (55.3%).

**By category (descriptive, label agreement / below τ):** APCS-v2's advantage over fixed 0.5 came mainly from
creative (44% / 39% vs 13% / 84%) and summarisation (52% / 36% vs 36% / 26%); fixed 0.5 was ahead on QA
(45% vs 39%), and instruction was level (43% vs 42%). The lookup did worst on the fresh instruction items
(13% agreement, 87% below τ) because it assigns rate 0.3 to instruction, and the fresh instruction items are
templated text-processing tasks rather than the short standalone instructions it was derived from.

## 3. Selectors on the stability sample (secondary)

| Paired difference | APCS-v2 − fixed 0.5 | APCS-v2 − category lookup |
|---|--:|--:|
| Label agreement | +4.5 points [−1.5, +10.3] (inconclusive) | −3.0 points [−10.8, +4.8] (inconclusive) |
| Below τ | −5.5 points [−10.5, −0.5] | −11.8 points [−18.0, −5.8] |
| Mean TCR | −0.048 [−0.074, −0.023] | −0.098 [−0.120, −0.076] |
| Total charge, relative | +2.7% [−1.8, +8.0] | −3.5% [−8.1, +0.9] |
| QA gold match (n = 50) | +4.0 points [−4.0, +12.0] | +4.0 points [−4.0, +12.0] |

Policy levels: APCS-v2 38.2% agreement, 30.2% below τ, TCR 0.465; fixed 0.5 33.7%, 35.7%, 0.512; lookup
41.2%, 42.0%, 0.562; no compression 11.5%, 0%, 0. With labels re-derived three times, APCS-v2's agreement
advantage over fixed 0.5 on the original exam prompts (H1 in Exp 11: +5.8 points) is +4.5 points with an
interval that includes zero, and APCS-v2 and the lookup remain tied on agreement, as in Exp 13. APCS-v2's
lower share of threshold failures and lower compression replicate.

## Unavailable or limited material

- **Instruction:** no cached source of fresh standalone Arabic user instructions was available (CIDAR and
  Aya were used in development). Fresh instruction items are templated text-processing tasks over XL-Sum
  news text.
- **Creative:** no sourced creative-writing prompts exist in the project's sources; fresh creative items are
  templated creative tasks seeded by XL-Sum news excerpts.
- These two categories therefore test transfer to a different prompt form as well as different content, and
  category-based rules are exposed to that shift.

## Limitations

- One model; three repeats per prompt; one threshold (τ = 0.65) and one scorer.
- Labels and τ failures depend on BERTScore against a single same-repeat reference; no human judgement.
- QA comparisons rest on 50 prompts per sample.
- The fresh set uses two sources (TyDi QA, XL-Sum), so content diversity is narrower than in the exam.
