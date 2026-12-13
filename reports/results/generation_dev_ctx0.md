# T10 answer pipeline on eval/dev.jsonl (DEV: tuning data, a fit, not a held-out result)

42 queries, 18 unanswerable. Coverage threshold **tau = 0.85** (config; chosen by balanced accuracy of abstention on the 1.5B runs). Balanced-accuracy optimum of this run: 0.7. Premise context: 0.

| model | balanced acc. | abstain precision | abstain recall | false-abstention rate | tp/fp/fn/tn | own best tau (BA) | BA without retry |
|---|---|---|---|---|---|---|---|
| 1.5B | 0.77 [0.67, 0.88] | 0.62 [0.44, 0.81] | 1.00 [1.00, 1.00] | 0.46 [0.25, 0.65] | 18/11/0/13 | 0.7 (0.78) | 0.75 |
| 0.5B | 0.60 [0.49, 0.70] | 0.49 [0.32, 0.66] | 0.94 [0.82, 1.00] | 0.75 [0.56, 0.92] | 17/18/1/6 | 0.0 (0.67) | 0.60 |

Brackets: bootstrap 95% intervals over queries (2,000 resamples).

## Answers and verification

| model | answered / answerable | gold-figure recall (answered) | fact cites a gold doc | claims: supported / unsupported / contradicted / uncited | inferences | citations repaired | median ms: retrieve / gen r1 / verify r1 / total | tokens/s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|
| 1.5B | 13 / 24 | 0.8824 (of 17) | 10 | 41 / 41 / 4 / 2 | 16 | 17 | 73 / 1668 / 152 / 3810 | 18.8 | 4342 |
| 0.5B | 6 / 24 | 1.0 (of 8) | 4 | 23 / 30 / 8 / 17 | 5 | 9 | 83 / 1258 / 237 / 3202 | 22.0 | 2641 |

Total latency includes the retry round, which this evaluation always computes (force_retry) to simulate every tau; with the configured tau only queries below it pay for it.

## Tau curve

| model | tau | balanced acc. | false-abstention rate | abstain recall | answered / 24 | gold figures found / in answered |
|---|---|---|---|---|---|---|
| 1.5B | 0.0 | 0.68 | 0.42 | 0.78 | 14 | 16 / 20 |
| 1.5B | 0.05 | 0.74 | 0.25 | 0.72 | 18 | 19 / 26 |
| 1.5B | 0.1 | 0.74 | 0.25 | 0.72 | 18 | 19 / 26 |
| 1.5B | 0.15 | 0.74 | 0.25 | 0.72 | 18 | 19 / 26 |
| 1.5B | 0.2 | 0.74 | 0.25 | 0.72 | 18 | 19 / 26 |
| 1.5B | 0.25 | 0.74 | 0.25 | 0.72 | 18 | 19 / 26 |
| 1.5B | 0.3 | 0.74 | 0.25 | 0.72 | 18 | 19 / 26 |
| 1.5B | 0.35 | 0.74 | 0.25 | 0.72 | 18 | 19 / 26 |
| 1.5B | 0.4 | 0.74 | 0.25 | 0.72 | 18 | 19 / 26 |
| 1.5B | 0.45 | 0.74 | 0.25 | 0.72 | 18 | 19 / 26 |
| 1.5B | 0.5 | 0.74 | 0.25 | 0.72 | 18 | 19 / 26 |
| 1.5B | 0.55 | 0.76 | 0.25 | 0.78 | 18 | 19 / 26 |
| 1.5B | 0.6 | 0.76 | 0.25 | 0.78 | 18 | 19 / 26 |
| 1.5B | 0.65 | 0.72 | 0.33 | 0.78 | 16 | 17 / 22 |
| 1.5B | 0.7 | 0.78 | 0.38 | 0.94 | 15 | 17 / 22 |
| 1.5B | 0.75 | 0.78 | 0.38 | 0.94 | 15 | 17 / 22 |
| 1.5B | 0.8 | 0.74 | 0.46 | 0.94 | 13 | 15 / 17 |
| 1.5B | 0.85 | 0.77 | 0.46 | 1.00 | 13 | 15 / 17 |
| 1.5B | 0.9 | 0.77 | 0.46 | 1.00 | 13 | 15 / 17 |
| 1.5B | 0.95 | 0.77 | 0.46 | 1.00 | 13 | 15 / 17 |
| 1.5B | 1.0 | 0.77 | 0.46 | 1.00 | 13 | 15 / 17 |
| 0.5B | 0.0 | 0.67 | 0.54 | 0.89 | 11 | 13 / 16 |
| 0.5B | 0.05 | 0.63 | 0.46 | 0.72 | 13 | 14 / 22 |
| 0.5B | 0.1 | 0.63 | 0.46 | 0.72 | 13 | 14 / 22 |
| 0.5B | 0.15 | 0.63 | 0.46 | 0.72 | 13 | 14 / 22 |
| 0.5B | 0.2 | 0.63 | 0.46 | 0.72 | 13 | 14 / 22 |
| 0.5B | 0.25 | 0.63 | 0.46 | 0.72 | 13 | 14 / 22 |
| 0.5B | 0.3 | 0.63 | 0.46 | 0.72 | 13 | 14 / 22 |
| 0.5B | 0.35 | 0.61 | 0.50 | 0.72 | 12 | 14 / 19 |
| 0.5B | 0.4 | 0.61 | 0.50 | 0.72 | 12 | 14 / 19 |
| 0.5B | 0.45 | 0.61 | 0.50 | 0.72 | 12 | 14 / 19 |
| 0.5B | 0.5 | 0.61 | 0.50 | 0.72 | 12 | 14 / 19 |
| 0.5B | 0.55 | 0.62 | 0.54 | 0.78 | 11 | 13 / 16 |
| 0.5B | 0.6 | 0.62 | 0.54 | 0.78 | 11 | 13 / 16 |
| 0.5B | 0.65 | 0.60 | 0.58 | 0.78 | 10 | 12 / 15 |
| 0.5B | 0.7 | 0.62 | 0.71 | 0.94 | 7 | 7 / 8 |
| 0.5B | 0.75 | 0.62 | 0.71 | 0.94 | 7 | 7 / 8 |
| 0.5B | 0.8 | 0.60 | 0.75 | 0.94 | 6 | 8 / 8 |
| 0.5B | 0.85 | 0.60 | 0.75 | 0.94 | 6 | 8 / 8 |
| 0.5B | 0.9 | 0.60 | 0.75 | 0.94 | 6 | 8 / 8 |
| 0.5B | 0.95 | 0.60 | 0.75 | 0.94 | 6 | 8 / 8 |
| 0.5B | 1.0 | 0.60 | 0.75 | 0.94 | 6 | 8 / 8 |
