# Findings: Follow-up 17 (Paper 2): cue × compression factorial and English control

The run followed `PROTOCOL.md`, saved before any call, with no deviations. It made 1,200 final calls on 2026-12-08 (19:53–19:58 UTC), all returning `gpt-5.6-luna`:
- 0 failures and 0 retries;
- 2 answers truncated, both retained.

| Cost item | US$ |
|---|--:|
| Final calls | 0.1323 |
| Translation (264 calls) | 0.0236 |
| Pilot | 0.0117 |
| **Total** | **0.1676** (budget 0.40) |

The rebuilt Arabic P, A and B texts were identical to Exp 14 for all 132 prompts. The new Arabic cells replicated Exp 14 within 1% (U +0.3%, P −0.8%, A +0.5%, B +0.7%).

Values below are changes in total charge (ratio of summed charges − 1) with 95% paired bootstrap intervals; n = 120 prompts. Machine translation left one Arabic word in one prompt, and every translated cue kept its number.

| Contrast | Arabic | English |
|---|--:|--:|
| Plain compression vs uncompressed (P vs U) | +12.4% [0.6, 25.8] | +11.0% [−0.5, +24.1] |
| Compression, cue absent (A vs U0) | +60.2% [30.9, 94.9] | +24.2% [7.6, 43.2] |
| Compression, cue present (B vs U) | −5.3% [−12.1, +1.9] | +0.4% [−6.5, +7.7] |
| Cue, uncompressed (U vs U0) | −27.5% [−38.9, −15.4] | −22.9% [−34.0, −10.7] |
| Cue, compressed (B vs A) | −57.1% [−62.4, −50.8] | −37.7% [−46.4, −27.3] |
| Interaction (B/A)/(U/U0) | −40.9% [−50.8, −28.5] | −19.2% [−27.4, −10.2] |
| Mean output, tokens (U, U0, P, A, B) | 58.5, 90.5, 79.5, 167.7, 64.4 | 44.6, 64.5, 61.0, 93.3, 53.6 |
| Compliance, 86 numeric cues (U, U0, P, A, B) | 97.7, 51.2, 89.5, 37.2, 98.8% | 86.0, 43.0, 72.1, 36.0, 88.4% |
| Cue words kept by P (mean; whole cue) | 55.9%; 7.5% | 56.8%; 5.8% |

Language differences, as ratios of ratios between English and Arabic:
- for plain compression, (P/U) in English vs Arabic: −1.2% [−12.7, +11.6];
- for the cue under compression, (B/A) in English vs Arabic: +45.3% [22.8, 71.4].

## What this shows

- **Compression itself lengthened answers.** Without a cue it raised the charge by 60% in Arabic and 24% in English. An intact length instruction cancelled the increase in both languages. The cue mattered more after compression than before (the negative interaction in both languages).
- **The cost increase from plain compression is not specific to Arabic.** It was the same size in English, and the two languages kept a similar share of cue words.
- **Arabic payloads lengthened more.** Compressed Arabic payloads produced more additional output, so the cue's effect under compression was larger in Arabic.
- **Limitations:**
  - the English versions are machine translations;
  - English QA gold matching and similarity were not measured;
  - there is one model and one keep fraction.
