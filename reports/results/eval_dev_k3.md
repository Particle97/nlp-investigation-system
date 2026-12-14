# DEV (tuning data: a fit, not a held-out result) — end-to-end evaluation

Split `dev`: 42 queries (24 answerable). Config hash `d6e480cfc497e910`; overrides ['retrieval.top_k=3']; git `399ee85`.

## Answers

| system | LLM | abstain BA [95% CI] | abstain recall | false abst. | token F1 [95% CI] | token R | gold-figure R [95% CI] | cite prec. chunk [95% CI] | cite prec. doc | unans. answered | p50 / p95 total s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | llm | 0.826 [0.71, 0.93] | 0.944 | 0.292 | 0.259 [0.16, 0.36] | 0.483 | 0.488 [0.27, 0.70] | 0.423 [0.20, 0.73] | 0.615 | 1 | 3.3 / 19.5 | 4511 |

Token F1 / recall and gold-figure recall are over answerable queries, an abstention scoring 0; citation precision is over the citations of supported facts. Exact match, per-stage latency (p50/p90/p95) and evidence chunks shown are in the JSON.
