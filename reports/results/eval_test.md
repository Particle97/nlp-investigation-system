# TEST (run once, frozen config) — end-to-end evaluation

Split `test`: 54 queries (49 answerable). Config hash `cb7a9935e1d477ed`; overrides none; git `25bf306`.

## Retrieval (49 answerable queries, gold chunks from eval.gold)

| strategy | R@3 | R@5 | R@8 | R@10 | MRR@10 | nDCG@8 | nDCG@10 | doc R@8 | ms/query (p50) |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.418 | 0.541 | 0.582 | 0.643 | 0.431 | 0.446 | 0.465 | 0.898 | 5.5 |
| dense | 0.316 | 0.337 | 0.367 | 0.398 | 0.284 | 0.294 | 0.304 | 0.735 | 30.0 |
| hybrid | 0.367 | 0.449 | 0.602 | 0.643 | 0.378 | 0.415 | 0.428 | 0.857 | 37.9 |
| routed | 0.418 | 0.490 | 0.612 | 0.612 | 0.391 | 0.438 | 0.438 | 0.898 | 51.0 |
| hybrid_multihop | 0.367 | 0.449 | 0.561 | 0.582 | 0.362 | 0.398 | 0.404 | 0.837 | 62.4 |
| routed_multihop | 0.449 | 0.500 | 0.622 | 0.612 | 0.389 | 0.443 | 0.440 | 0.878 | 70.1 |

## Answers

| system | LLM | abstain BA [95% CI] | abstain recall | false abst. | token F1 [95% CI] | token R | gold-figure R [95% CI] | cite prec. chunk [95% CI] | cite prec. doc | unans. answered | p50 / p95 total s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | llm | 0.867 [0.80, 0.93] | 1.000 | 0.265 | 0.174 [0.12, 0.23] | 0.331 | 0.268 [0.17, 0.37] | 0.324 [0.19, 0.50] | 0.500 | 0 | 4.2 / 13.5 | 4864 |
| bm25_rag | llm | 0.796 [0.73, 0.86] | 1.000 | 0.408 | 0.148 [0.10, 0.20] | 0.294 | 0.250 [0.16, 0.35] | 0.425 [0.27, 0.63] | 0.617 | 0 | 3.7 / 14.1 | 4764 |
| dense_rag | llm | 0.745 [0.68, 0.82] | 1.000 | 0.510 | 0.125 [0.08, 0.18] | 0.228 | 0.188 [0.10, 0.29] | 0.210 [0.09, 0.39] | 0.605 | 0 | 4.1 / 18.9 | 4807 |
| no_router | llm | 0.816 [0.75, 0.88] | 1.000 | 0.367 | 0.165 [0.12, 0.21] | 0.355 | 0.268 [0.16, 0.39] | 0.370 [0.22, 0.54] | 0.652 | 0 | 5.2 / 16.5 | 4974 |
| no_multihop | llm | 0.857 [0.79, 0.92] | 1.000 | 0.286 | 0.178 [0.13, 0.23] | 0.331 | 0.304 [0.20, 0.42] | 0.349 [0.20, 0.54] | 0.524 | 0 | 3.7 / 13.0 | 4864 |
| no_verifier | llm | 0.759 [0.46, 0.97] | 0.600 | 0.082 | 0.202 [0.16, 0.25] | 0.429 | 0.348 [0.25, 0.45] | 0.284 [0.17, 0.42] | 0.443 | 2 | 2.8 / 8.1 | 4035 |
| full | llm_small | 0.735 [0.67, 0.80] | 1.000 | 0.531 | 0.089 [0.05, 0.14] | 0.147 | 0.134 [0.07, 0.20] | 0.393 [0.19, 0.59] | 0.643 | 0 | 3.8 / 9.1 | 2982 |

Token F1 / recall and gold-figure recall are over answerable queries, an abstention scoring 0; citation precision is over the citations of supported facts. Exact match, per-stage latency (p50/p90/p95) and evidence chunks shown are in the JSON.
