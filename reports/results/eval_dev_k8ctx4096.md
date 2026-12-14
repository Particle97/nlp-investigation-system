# DEV (tuning data: a fit, not a held-out result) — end-to-end evaluation

Split `dev`: 42 queries (24 answerable). Config hash `aa7b2e4dc73c934f`; overrides ['retrieval.top_k=8', 'generation.max_context_tokens=4096']; git `399ee85`.

## Answers

| system | LLM | abstain BA [95% CI] | abstain recall | false abst. | token F1 [95% CI] | token R | gold-figure R [95% CI] | cite prec. chunk [95% CI] | cite prec. doc | unans. answered | p50 / p95 total s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | llm | 0.847 [0.74, 0.95] | 0.944 | 0.250 | 0.235 [0.16, 0.32] | 0.512 | 0.634 [0.42, 0.82] | 0.390 [0.18, 0.73] | 0.561 | 1 | 4.5 / 25.1 | 4976 |

Token F1 / recall and gold-figure recall are over answerable queries, an abstention scoring 0; citation precision is over the citations of supported facts. Exact match, per-stage latency (p50/p90/p95) and evidence chunks shown are in the JSON.
