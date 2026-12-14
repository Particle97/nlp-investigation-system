# DEV (tuning data: a fit, not a held-out result) — end-to-end evaluation

Split `dev`: 42 queries (24 answerable). Config hash `41455e4336248ead`; overrides ['generation.max_context_tokens=1024']; git `399ee85`.

## Answers

| system | LLM | abstain BA [95% CI] | abstain recall | false abst. | token F1 [95% CI] | token R | gold-figure R [95% CI] | cite prec. chunk [95% CI] | cite prec. doc | unans. answered | p50 / p95 total s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | llm | 0.826 [0.71, 0.93] | 0.944 | 0.292 | 0.255 [0.17, 0.34] | 0.516 | 0.512 [0.30, 0.72] | 0.458 [0.23, 0.71] | 0.708 | 1 | 2.8 / 8.5 | 4446 |

Token F1 / recall and gold-figure recall are over answerable queries, an abstention scoring 0; citation precision is over the citations of supported facts. Exact match, per-stage latency (p50/p90/p95) and evidence chunks shown are in the JSON.
