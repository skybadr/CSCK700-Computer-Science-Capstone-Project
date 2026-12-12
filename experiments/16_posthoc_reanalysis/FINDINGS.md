# Findings: Exp 16 post hoc re-analyses (2026-12-08)

All numbers come from `results/*.json`. Similarity, threshold failures, gold-answer matching and
length compliance are automated measures. Intervals are 95% paired percentile bootstraps over
prompts (10,000 resamples, seed 2026). Where a prompt has three repeats, they are kept together.

## 1. Text release

`release_text/` (zip 0.37 MB) contains all 1,400 benchmark records with their original partitions.

- **Text included (1,133 records):** CIDAR 334, TyDi QA 223, XL-Sum 210, synthetic briefs 210, Aya 156.
- **ID-only (267 records):** EASC 140 and ARCD 127, because their terms are unresolved. Each keeps the SHA-256 of its withheld text, and `withheld_text.py restore` rebuilds them.
- **Also included:** TyDi QA gold answers for all 223 TyDi records (159 added from `qa_gold_v2.json`), the Exp 14 prompt set and condition texts, the Exp 15 transfer set, and the Exp 15 exam-subsample IDs.
- **Licences:** `LICENCES.md` gives per-source terms. XL-Sum items are redistributed under CC BY-NC-SA 4.0, and there is no blanket dataset licence.
- **Not included:** generated answers and compressed prompts of the main grid.

Nothing was uploaded.

## 2. Cost study: follow-up conditions relative to uncompressed calls (U), n = 120

| Condition | Total charge vs U | Mean in / out | Compliance (86 cues) | QA gold (40) |
|---|--:|--:|--:|--:|
| U_rep (repeat of U) | +2.3% [0.2, 4.7] | 132.5 / 60.2 | 97.7% | 42.5% |
| P plain LLMLingua-2 | +13.5% [1.0, 27.4] | 66.6 / 80.2 | 84.9% | 20.0% |
| K plain + 200 cap | +10.3% [0.3, 20.6] | 66.6 / 77.6 | 88.4% | 22.5% |
| S protected | −5.5% [−12.0, +1.0] | 70.3 / 64.3 | 98.8% | 22.5% |
| B payload + cue | −5.7% [−11.8, +0.8] | 71.6 / 63.9 | 98.8% | 22.5% |
| A payload alone | +120.6% [90.7, 153.3] | 63.0 / 166.9 | 37.2% | 20.0% |
| C payload + neutral | +124.5% [94.8, 157.6] | 71.6 / 168.6 | 31.4% | 22.5% |

U itself: 132.5 / 58.3 tokens, compliance 97.7%, QA gold 42.5%.

- S vs P: −16.8% [−23.8, −9.2].
- Plain compression lost the marker in 39 prompts. There the charge rose by 53.5% [19.6, 88.8]; in the other 81 prompts it changed by −1.4% [−10.8, +8.3].
- B vs U by task: QA −25.3% [−30.4, −19.4], summarisation −4.5% [−9.0, +0.7], instruction +5.5% [−10.5, +25.1].
- The pre-specified 58% effect (B vs C) holds, but it is conditional on a cue-free payload. That payload costs more than twice an uncompressed call.

## 3. Selector: regret and a learned baseline

Utility is TCR when an answer meets τ and TCR − λ when it does not. Regret is the best candidate's utility minus the chosen candidate's utility. At λ = 1, the oracle is exactly the best-balance label.

- **Single best fixed policy:** fixed 0.7, chosen on development data by regret at λ = 1. Development regret was 0.287 for 0.7 and 0.336 for 0.5.
- **Predict-then-select baseline:** one GradientBoostingRegressor per LLMLingua-2 rate, using the APCS-v2 features and trained on the 800 development prompts only. It picks the most compressive rate whose predicted F1 ≥ τ + δ. It was tuned by 10-fold development CV in two versions:
  - by agreement: depth 2, 300 stages, δ = 0;
  - by regret: depth 3, 100 stages, δ = 0.025.

| Regret, λ = 1 | Exam (400) | Transfer (200 × 3) | Exam subsample (200 × 3) |
|---|--:|--:|--:|
| Predict-then-select, regret-tuned | **0.281** | **0.271** | **0.266** |
| Predict-then-select, agreement-tuned | 0.301 | 0.308 | 0.294 |
| Fixed 0.7 | 0.307 | 0.311 | 0.326 |
| APCS-v2 | 0.313 | 0.318 | 0.312 |
| Fixed 0.5 | 0.338 | 0.354 | 0.319 |
| Category lookup | 0.364 | 0.414 | 0.332 |
| Fixed 0.3 | 0.434 | 0.473 | 0.423 |
| No compression | 0.454 | 0.393 | 0.475 |

**APCS-v2 against fixed policies (λ = 1):**

| Sample | APCS-v2 − fixed 0.7 | APCS-v2 − fixed 0.5 |
|---|--:|--:|
| Exam | +0.006 [−0.039, +0.051] | −0.026 [−0.054, +0.002] |
| Transfer | +0.007 [−0.045, +0.061] | −0.035 [−0.069, −0.001] |

Measured as the share of fixed 0.7's regret removed, APCS-v2 scores −2% on the exam, −2% on the transfer sample and +4% on the exam subsample.

**Regret-tuned predict-then-select against APCS-v2:**

| Sample | Regret difference |
|---|--:|
| Exam | −0.032 [−0.067, +0.004] |
| Transfer | −0.048 [−0.086, −0.010] |
| Exam subsample | −0.046 [−0.092, −0.001] |

- Share of fixed 0.7's regret removed: 9%, 13% and 19%.
- On the exam it left 10.5 [6.8, 14.3] points fewer answers below τ, with mean TCR 0.073 lower.
- Against fixed 0.7 the difference was −0.026 [−0.058, +0.008] on the exam and −0.040 [−0.082, +0.004] on the transfer sample.

**Other weights:**
- At λ = 0.5 the exam regrets are close: tree 0.172, fixed 0.5 0.171, lookup 0.137.
- At λ = 0.25, fixed 0.3 is lowest (0.015).
- No policy is best at every λ.

**Matched compression and creative prompts:**
- At the tree's mean TCR on the exam (0.484), a mixture of fixed 0.5 and 0.7 (weight 0.86 on 0.5) leaves 36.4% of answers below τ, against 34.2% for the tree. The difference is −2.1 points [−5.7, +1.3].
- Without creative prompts, APCS-v2 minus fixed 0.5 in agreement is +2.35 [−2.65, +7.06] on the exam and +3.56 [−2.67, +10.0] on the transfer sample.

**Interpretation.** The pre-specified H1 and H2 stand. Under a regret measure in which every failure outweighs any compression gain, however, APCS-v2 is no better than the most conservative fixed policy. A simple learned baseline does better, mainly by avoiding failures.
