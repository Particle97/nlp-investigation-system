# T10 answer pipeline on eval/dev.jsonl (DEV: tuning data, a fit, not a held-out result)

42 queries, 18 unanswerable. Coverage threshold tau tuned on the 1.5B runs by balanced accuracy of abstention: **tau = 0.85** (config: 0.5).

| model | balanced acc. | abstain precision | abstain recall | false-abstention rate | tp/fp/fn/tn | own best tau (BA) | BA without retry |
|---|---|---|---|---|---|---|---|
| 1.5B | 0.77 [0.67, 0.88] | 0.62 [0.44, 0.81] | 1.00 [1.00, 1.00] | 0.46 [0.25, 0.65] | 18/11/0/13 | 0.85 (0.77) | 0.73 |
| 0.5B | 0.59 [0.47, 0.71] | 0.48 [0.31, 0.67] | 0.89 [0.73, 1.00] | 0.71 [0.52, 0.88] | 16/17/2/7 | 0.7 (0.60) | 0.58 |

Brackets: bootstrap 95% intervals over queries (2,000 resamples).

## Answers and verification

| model | answered / answerable | gold-figure recall (answered) | fact cites a gold doc | claims: supported / unsupported / contradicted / uncited | inferences | citations repaired | median ms: retrieve / gen r1 / verify r1 / total | tokens/s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|
| 1.5B | 13 / 24 | 0.8824 (of 17) | 10 | 38 / 16 / 10 / 1 | 3 | 16 | 80 / 1855 / 122 / 4407 | 15.9 | 4372 |
| 0.5B | 7 / 24 | 0.9091 (of 11) | 5 | 23 / 22 / 11 / 12 | 2 | 9 | 76 / 1048 / 222 / 3090 | 23.8 | 2661 |

Total latency includes the retry round, which this evaluation always computes (force_retry) to simulate every tau; with the tuned tau only queries below it pay for it.
