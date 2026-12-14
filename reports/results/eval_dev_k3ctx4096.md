# DEV (tuning data: a fit, not a held-out result) — end-to-end evaluation

Split `dev`: 42 queries (24 answerable). Config hash `cb7a9935e1d477ed`; overrides ['retrieval.top_k=3', 'generation.max_context_tokens=4096']; git `399ee85`.

## Answers

| system | LLM | abstain BA [95% CI] | abstain recall | false abst. | token F1 [95% CI] | token R | gold-figure R [95% CI] | cite prec. chunk [95% CI] | cite prec. doc | unans. answered | p50 / p95 total s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | llm | 0.847 [0.74, 0.95] | 0.944 | 0.250 | 0.289 [0.19, 0.39] | 0.529 | 0.585 [0.38, 0.79] | 0.500 [0.26, 0.77] | 0.750 | 1 | 3.6 / 12.7 | 4663 |

Token F1 / recall and gold-figure recall are over answerable queries, an abstention scoring 0; citation precision is over the citations of supported facts. Exact match, per-stage latency (p50/p90/p95) and evidence chunks shown are in the JSON.
