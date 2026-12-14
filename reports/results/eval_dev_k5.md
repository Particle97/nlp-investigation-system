# DEV (tuning data: a fit, not a held-out result) — end-to-end evaluation

Split `dev`: 42 queries (24 answerable). Config hash `de3fe7da74dba0f8`; overrides ['retrieval.top_k=5']; git `399ee85`.

## Answers

| system | LLM | abstain BA [95% CI] | abstain recall | false abst. | token F1 [95% CI] | token R | gold-figure R [95% CI] | cite prec. chunk [95% CI] | cite prec. doc | unans. answered | p50 / p95 total s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | llm | 0.806 [0.69, 0.91] | 0.944 | 0.333 | 0.290 [0.18, 0.41] | 0.508 | 0.561 [0.32, 0.79] | 0.400 [0.20, 0.75] | 0.667 | 1 | 4.1 / 25.7 | 4818 |

Token F1 / recall and gold-figure recall are over answerable queries, an abstention scoring 0; citation precision is over the citations of supported facts. Exact match, per-stage latency (p50/p90/p95) and evidence chunks shown are in the JSON.
