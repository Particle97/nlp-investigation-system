# §G resource and design experiments (DEV only)

Every number below is a DEV result (eval/dev.jsonl: 42 queries, 24 answerable). With 24 answerable queries one query moves Recall@8 by about 0.04, so small differences are noise. Selection rule, fixed before the sweeps:

> (fixed before any sweep ran; see docs/tickets/T11.md):   retrieval settings (chunk size, embedding model, index type, top-k for retrieval)       primary = chunk Recall@8 of the system's retrieval, secondary = MRR@10   generation settings (LLM size, top-k for generation, context length)       primary = abstention balanced accuracy, secondary = gold-figure recall   A setting moves away from the current config value only if the candidate is better on the primary metric, not worse on   the secondary, and fits in 6 GB. For chunk size and embedding model (a change would rebuild T04 enrichment and invalidate   the T08-T10 dev tuning) the primary gain must also be >= 0.10.

## LLM size (Qwen2.5 1.5B vs 0.5B, full system, tau 0.7)

| model | abstain BA | false abst. | gold-figure R | token F1 | cite prec. chunk | p50 / p95 s | generate p50 s | tok/s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 0.806 | 0.333 | 0.439 | 0.229 | 0.458 | 4.1 / 19.1 | 2.2 | 14.2 | 4976 |
| Qwen2.5-0.5B | 0.625 | 0.583 | 0.317 | 0.208 | 0.600 | 4.2 / 23.3 | 1.5 | 16.7 | 2979 |

Decision: **1.5B** (kept: no candidate beats the current value under the rule). Sources: `eval_dev.json`, `eval_dev_llm_small.json` (T10's own size comparison: `generation_dev.json`).

## Chunk size (TEXT documents re-chunked, CSV/JSON rows unchanged; retrieval only: BM25 + dense, no graph; 24 answerable dev queries)

Embedding model `sentence-transformers/all-MiniLM-L6-v2` reads at most 256 word pieces: 512-token chunks are truncated for the dense retriever (BM25 sees all of them).

| size / overlap | chunks | index MB | bm25 R@8 | dense R@8 | hybrid R@8 | routed R@8 | routed MRR@10 | routed nDCG@10 | routed ms p50 |
|---|---|---|---|---|---|---|---|---|---|
| 128 / 16 | 112556 | 407.0 | 0.729 | 0.646 | 0.750 | 0.688 | 0.483 | 0.517 | 44.0 |
| 256 / 32 | 109380 | 397.1 | 0.688 | 0.521 | 0.688 | 0.688 | 0.402 | 0.451 | 44.9 |
| 512 / 64 | 107950 | 392.5 | 0.708 | 0.479 | 0.688 | 0.688 | 0.416 | 0.462 | 43.2 |

Decision: **256** (kept: no candidate beats the current value under the rule). Source: `exp_chunk_size_dev.json`.

## Embedding model (dense index over the 3,323 TEXT chunks, 256 tokens; BM25 + graph over all chunks)

| model | dim | params M | max tokens | embed chunks/s | dense index MB | dense R@8 | dense MRR@10 | hybrid R@8 | routed R@8 | routed MRR@10 | dense ms p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | 384 | 22.7 | 256 | cached | 8.8 | 0.521 | 0.338 | 0.688 | 0.667 | 0.422 | 7.5 |
| BAAI/bge-small-en-v1.5 | 384 | 33.4 | 512 | 315.7 | 8.8 | 0.688 | 0.464 | 0.750 | 0.708 | 0.466 | 11.7 |

Decision: **sentence-transformers/all-MiniLM-L6-v2** (kept: no candidate beats the current value under the rule). Source: `exp_embedding_dev.json`. dense index over the TEXT chunks only (pdf/html) for both models; BM25 and graph over all chunks; 256-token chunks of the main store. bge-small is used without its query instruction prefix (v1.5 is documented to work without it). Gold items in CSV rows are reachable only through BM25/graph in both arms.

## Exact (flat) vs approximate (HNSW M=32, efSearch=512) dense index, 109380 chunks

| index | file MB | dense R@8 | dense MRR@10 | routed R@8 | routed MRR@10 | dense ms p50 | routed ms p50 |
|---|---|---|---|---|---|---|---|
| flat | 160.2 | 0.521 | 0.338 | 0.667 | 0.443 | 32.3 | 49.0 |
| hnsw | 188.6 | 0.479 | 0.297 | 0.625 | 0.401 | 19.1 | 28.6 |

Reused T05 check (`flat_vs_hnsw_dev.json`, 16 older dev queries): top-8 overlap with exact search 0.9922 (min 0.875), index search 1.16 ms flat; HNSW build 9.32 s vs flat 0.81 s. efSearch sweep: 16: 0.55, 32: 0.56, 64: 0.73, 128: 0.86, 256: 0.93, 512: 0.99, 1024: 0.99.

Decision: **flat** (kept: no candidate beats the current value under the rule).

## Retrieval depth top-k (24 answerable dev queries)

| strategy | R@3 | R@5 | R@8 | R@10 | nDCG@3 | nDCG@5 | nDCG@8 | nDCG@10 | MRR@10 | ms p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.604 | 0.688 | 0.688 | 0.708 | 0.499 | 0.535 | 0.535 | 0.542 | 0.532 | 5.4 |
| dense | 0.375 | 0.500 | 0.500 | 0.604 | 0.299 | 0.351 | 0.351 | 0.384 | 0.334 | 32.0 |
| hybrid | 0.562 | 0.667 | 0.667 | 0.708 | 0.475 | 0.522 | 0.522 | 0.530 | 0.515 | 39.1 |
| routed | 0.500 | 0.542 | 0.625 | 0.667 | 0.406 | 0.423 | 0.450 | 0.458 | 0.429 | 47.1 |
| hybrid_multihop | 0.562 | 0.625 | 0.667 | 0.708 | 0.475 | 0.504 | 0.522 | 0.530 | 0.515 | 62.0 |
| routed_multihop | 0.500 | 0.500 | 0.625 | 0.667 | 0.400 | 0.400 | 0.446 | 0.453 | 0.422 | 78.0 |

Generation with top-k chunks (full system, 1.5B; the evidence budget is generation.max_context_tokens):

| k | chunks shown (median) | prompt tokens (median) | abstain BA | gold-figure R | token F1 | cite prec. chunk | p50 s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|
| 3 | 3.0 | 1196.5 | 0.826 | 0.488 | 0.259 | 0.423 | 3.3 | 4511 |
| 5 | 5.0 | 1809 | 0.806 | 0.561 | 0.290 | 0.400 | 4.1 | 4818 |
| 8 | 7.0 | 2194 | 0.806 | 0.439 | 0.229 | 0.458 | 4.1 | 4976 |
| 10 | 7.0 | 2196.0 | 0.757 | 0.390 | 0.185 | 0.360 | 3.6 | 4976 |

Decision (generation rule): **3** (kept: no candidate beats the current value under the rule). Retrieval alone keeps improving with k (more chunks, more chances), so it cannot pick k; the generation rule does.

## Context length (evidence budget in LLM tokens; full system, 1.5B, top-k 8)

| max context tokens | chunks shown | prompt tokens (median) | abstain BA | gold-figure R | token F1 | p50 s | generate p50 s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|
| 1024 | 3.0 | 1167.0 | 0.826 | 0.512 | 0.255 | 2.8 | 1.3 | 4446 |
| 4096 | 7.0 | 2194 | 0.806 | 0.439 | 0.229 | 4.1 | 2.2 | 4976 |

Decision: **1024** (changed: balanced_accuracy 0.806 -> 0.826 (gain +0.021), gold_figure_recall not worse).

## Joint choice: top-k x context length (full system, 1.5B, tau 0.7)

The one-axis sweeps picked k=3 (at 2k context) and 4k context (at k=8), which pull in opposite directions, so all four combinations were measured and ranked by abstention balanced accuracy, gold-figure recall as tie-breaker; if the best two are within one query (BA step 1/(2x18) = 0.028), the lower-memory / lower-latency one is preferred (author's rule, set before the two combined runs).

| top-k | max context | chunks shown | prompt tokens | abstain BA [95% CI] | gold-figure R [95% CI] | token F1 [95% CI] | cite prec. chunk | p50 / p95 s | GPU peak MB | file |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 4096 | 8.0 | 2691 | 0.847 [0.74, 0.95] | 0.634 [0.42, 0.82] | 0.235 [0.16, 0.32] | 0.390 | 4.5 / 25.1 | 4976 | `eval_dev_k8ctx4096.json` |
| 3 | 4096 | 3.0 | 1196.5 | 0.847 [0.74, 0.95] | 0.585 [0.38, 0.79] | 0.289 [0.19, 0.39] | 0.500 | 3.6 / 12.7 | 4663 | `eval_dev_k3ctx4096.json` |
| 3 | 2048 | 3.0 | 1196.5 | 0.826 [0.71, 0.93] | 0.488 [0.27, 0.70] | 0.259 [0.16, 0.36] | 0.423 | 3.3 / 19.5 | 4511 | `eval_dev_k3.json` |
| 8 | 2048 | 7.0 | 2194 | 0.806 [0.69, 0.91] | 0.439 [0.23, 0.68] | 0.229 [0.15, 0.32] | 0.458 | 4.1 / 19.1 | 4976 | `eval_dev.json` |

Replicate: the earlier k=8 / 4096 run (`eval_dev_ctx4096.json`) gave BA 0.847, gold-figure R 0.634, p50 3.9 s; the re-run 0.847, 0.634, 4.5 s (greedy decoding: quality should repeat exactly, latency varies run to run).

Decision: **top_k 3, max_context_tokens 4096** — top two within one query (BA 0.847 vs 0.847, gap 0.000 <= 0.028): the lower-memory / lower-latency one is preferred (GPU peak 4663 MB, p50 3.6 s); without the one-query rule, BA + gold-figure tie-breaker would pick k=8, 4096 tokens.

## Latency per stage (dev, p50 ms; total p50 / p95)

| system | retrieve (+multi-hop) | generate | verify | contradictions | total p50 | total p95 | retry rounds |
|---|---|---|---|---|---|---|---|
| full | 86 | 2178 | 216 | 54 | 4129 | 19081 | 27 |
| bm25_rag | 16 | 1819 | 262 | 49 | 2572 | 16943 | 26 |
| dense_rag | 48 | 2151 | 300 | 43 | 3993 | 13012 | 29 |
| no_router | 78 | 2017 | 306 | 60 | 4032 | 11606 | 28 |
| no_multihop | 59 | 1993 | 236 | 50 | 3585 | 17050 | 29 |
| no_verifier | 85 | 2275 | 2 | 46 | 2737 | 15472 | 16 |

## Final configuration (config.yaml)

| key | value in config.yaml | chosen by the rule | evidence |
|---|---|---|---|
| `models.llm` | `Qwen/Qwen2.5-1.5B-Instruct` | `Qwen/Qwen2.5-1.5B-Instruct` | `eval_dev.json`, `eval_dev_llm_small.json` |
| `chunking.size_tokens` | `256` | `256` | `exp_chunk_size_dev.json` |
| `retrieval.top_k` | `3` | `3` | `eval_dev.json`, `eval_dev_k3.json`, `eval_dev_k8ctx4096.json`, `eval_dev_k3ctx4096.json` |
| `models.embedding` | `sentence-transformers/all-MiniLM-L6-v2` | `sentence-transformers/all-MiniLM-L6-v2` | `exp_embedding_dev.json` |
| `retrieval.index_type` | `flat` | `flat` | `exp_index_dev.json`, `flat_vs_hnsw_dev.json` |
| `generation.max_context_tokens` | `4096` | `4096` | `eval_dev.json`, `eval_dev_k3.json`, `eval_dev_k8ctx4096.json`, `eval_dev_k3ctx4096.json` |

config.yaml matches every rule decision: **True**.
