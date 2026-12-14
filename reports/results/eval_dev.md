# DEV (tuning data: a fit, not a held-out result) — end-to-end evaluation

Split `dev`: 42 queries (24 answerable). Config hash `c538933065367efe`; overrides none; git `399ee85`.

## Retrieval (24 answerable queries, gold chunks from eval.gold)

| strategy | R@3 | R@5 | R@8 | R@10 | MRR@10 | nDCG@8 | nDCG@10 | doc R@8 | ms/query (p50) |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.604 | 0.688 | 0.688 | 0.708 | 0.532 | 0.535 | 0.542 | 0.958 | 5.4 |
| dense | 0.375 | 0.500 | 0.500 | 0.604 | 0.334 | 0.351 | 0.384 | 0.875 | 32.0 |
| hybrid | 0.562 | 0.667 | 0.667 | 0.708 | 0.515 | 0.522 | 0.530 | 0.958 | 39.1 |
| routed | 0.500 | 0.542 | 0.625 | 0.667 | 0.429 | 0.450 | 0.458 | 0.875 | 47.1 |
| hybrid_multihop | 0.562 | 0.625 | 0.667 | 0.708 | 0.515 | 0.522 | 0.530 | 0.958 | 62.0 |
| routed_multihop | 0.500 | 0.500 | 0.625 | 0.667 | 0.422 | 0.446 | 0.453 | 0.875 | 78.0 |

## Answers

| system | LLM | abstain BA [95% CI] | abstain recall | false abst. | token F1 [95% CI] | token R | gold-figure R [95% CI] | cite prec. chunk [95% CI] | cite prec. doc | unans. answered | p50 / p95 total s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | llm | 0.806 [0.69, 0.91] | 0.944 | 0.333 | 0.229 [0.15, 0.32] | 0.463 | 0.439 [0.23, 0.68] | 0.458 [0.20, 0.85] | 0.583 | 1 | 4.1 / 19.1 | 4976 |
| bm25_rag | llm | 0.778 [0.65, 0.90] | 0.889 | 0.333 | 0.231 [0.15, 0.32] | 0.465 | 0.537 [0.30, 0.76] | 0.517 [0.28, 0.85] | 0.690 | 2 | 2.6 / 16.9 | 4976 |
| dense_rag | llm | 0.764 [0.65, 0.87] | 0.944 | 0.417 | 0.198 [0.12, 0.28] | 0.424 | 0.488 [0.26, 0.70] | 0.348 [0.15, 0.67] | 0.609 | 1 | 4.0 / 13.0 | 4812 |
| no_router | llm | 0.806 [0.69, 0.91] | 0.944 | 0.333 | 0.261 [0.17, 0.37] | 0.469 | 0.561 [0.33, 0.78] | 0.433 [0.29, 0.64] | 0.700 | 1 | 4.0 / 11.6 | 4819 |
| no_multihop | llm | 0.785 [0.67, 0.90] | 0.944 | 0.375 | 0.204 [0.13, 0.29] | 0.422 | 0.366 [0.17, 0.61] | 0.391 [0.17, 0.77] | 0.565 | 1 | 3.6 / 17.0 | 4976 |
| no_verifier | llm | 0.708 [0.57, 0.84] | 0.500 | 0.083 | 0.292 [0.22, 0.36] | 0.624 | 0.610 [0.41, 0.80] | 0.306 [0.13, 0.61] | 0.556 | 9 | 2.7 / 15.5 | 3958 |

Token F1 / recall and gold-figure recall are over answerable queries, an abstention scoring 0; citation precision is over the citations of supported facts. Exact match, per-stage latency (p50/p90/p95) and evidence chunks shown are in the JSON.
