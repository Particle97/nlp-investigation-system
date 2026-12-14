# DEV (tuning data: a fit, not a held-out result) — end-to-end evaluation

Split `dev`: 42 queries (24 answerable). Config hash `c538933065367efe`; overrides none; git `399ee85`.

## Answers

| system | LLM | abstain BA [95% CI] | abstain recall | false abst. | token F1 [95% CI] | token R | gold-figure R [95% CI] | cite prec. chunk [95% CI] | cite prec. doc | unans. answered | p50 / p95 total s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | llm_small | 0.625 [0.49, 0.75] | 0.833 | 0.583 | 0.208 [0.10, 0.33] | 0.343 | 0.317 [0.09, 0.57] | 0.600 [0.25, 0.89] | 1.000 | 3 | 4.2 / 23.3 | 2979 |

Token F1 / recall and gold-figure recall are over answerable queries, an abstention scoring 0; citation precision is over the citations of supported facts. Exact match, per-stage latency (p50/p90/p95) and evidence chunks shown are in the JSON.
