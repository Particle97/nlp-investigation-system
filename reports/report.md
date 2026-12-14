# Intelligent Multi-Document Investigation System — evaluation report (T11 sections)

Domain: renewable energy and grid transition. Architecture, UI and the component walk-through are added in T12; this
part covers evaluation, baselines, ablations, runtime, the §G resource experiments, the verifier, failure analysis and
recommendations. **Every number below is read from a file in `reports/results/` (named next to it), produced by a script
in this repo.** Tuning used `eval/dev.jsonl` only; `eval/test.jsonl` was read once, by
`python -m nlpinv.eval.run_eval --final-test --llm both --small-systems full`, on the frozen configuration
(`reports/results/final_freeze.json`: hash `cb7a9935e1d477ed`, git `25bf306`).

## 1. Setup

- Corpus: 109,380 chunks (3,323 from PDF/HTML text, 106,412 CSV/JSON rows), 256-token chunks, MiniLM-L6 embeddings,
  exact (flat) FAISS index, BM25 written from scratch, relation graph (T04-T06).
- Final configuration (chosen on dev, `exp_summary_dev.md`): Qwen2.5-1.5B-Instruct, `retrieval.top_k` **3**,
  `generation.max_context_tokens` **4096**, flat index, 256-token chunks, all-MiniLM-L6-v2; verifier thresholds from T10,
  coverage threshold tau 0.7.
- Test set: 54 queries, 49 answerable (exact 9, temporal 9, semantic 8, relational 6,
  multihop 10, conflict 7) and 5 unanswerable. Dev: 42 queries (24 answerable, 18 not).
- Metrics. Retrieval: chunk-level Recall@k and MRR@k against gold chunks mapped from the evidence quotes (`eval.gold`),
  item-level nDCG@k (a chunk gains only if it covers an evidence item not covered higher up), doc-level Recall@8.
  Answers: abstention balanced accuracy / recall / false-abstention rate; token precision / recall / F1 and exact match of
  the answer text (supported facts + inferences) vs the reference answer, an abstention scoring 0; gold-figure recall
  (reference numbers found in the answer, T10 number parser); citation precision (cited chunk is a gold chunk / from a gold
  document). 95% bootstrap intervals over queries (2,000 resamples, seed 13).

## 2. Retrieval on test (49 answerable queries) — `eval_test.json`

| strategy | R@3 | R@5 | R@8 | R@10 | MRR@10 | nDCG@8 | nDCG@10 | doc R@8 | ms/query (p50) |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.418 | 0.541 | 0.582 | 0.643 | 0.431 | 0.446 | 0.465 | 0.898 | 5.5 |
| dense | 0.316 | 0.337 | 0.367 | 0.398 | 0.284 | 0.294 | 0.304 | 0.735 | 30.0 |
| hybrid | 0.367 | 0.449 | 0.602 | 0.643 | 0.378 | 0.415 | 0.428 | 0.857 | 37.9 |
| routed | 0.418 | 0.490 | 0.612 | 0.612 | 0.391 | 0.438 | 0.438 | 0.898 | 51.0 |
| hybrid_multihop | 0.367 | 0.449 | 0.561 | 0.582 | 0.362 | 0.398 | 0.404 | 0.837 | 62.4 |
| routed_multihop | 0.449 | 0.500 | 0.622 | 0.612 | 0.389 | 0.443 | 0.440 | 0.878 | 70.1 |

`routed_multihop` is the full system's evidence (T06 router + T08 multi-hop); `hybrid` is the no-router baseline (BM25 +
dense, RRF, equal weights). BM25 alone is the strongest single retriever on this corpus at small k (Recall@3 0.418, MRR@10
0.431); the full system has the best Recall@3 (0.449) and Recall@8 (0.622) but a lower MRR than BM25. Dense retrieval is
weakest (Recall@8 0.367): most gold facts are figures with names that BM25 matches exactly.

## 3. Answers on test — baselines and ablations — `eval_test.json`, `eval_test_per_query.csv`

| system | LLM | abstain BA [95% CI] | abstain recall | false abst. | token F1 [95% CI] | token R | gold-figure R [95% CI] | cite prec. chunk [95% CI] | cite prec. doc | unans. answered | p50 / p95 total s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | llm | 0.867 [0.80, 0.93] | 1.000 | 0.265 | 0.174 [0.12, 0.23] | 0.331 | 0.268 [0.17, 0.37] | 0.324 [0.19, 0.50] | 0.500 | 0 | 4.2 / 13.5 | 4864 |
| bm25_rag | llm | 0.796 [0.73, 0.86] | 1.000 | 0.408 | 0.148 [0.10, 0.20] | 0.294 | 0.250 [0.16, 0.35] | 0.425 [0.27, 0.63] | 0.617 | 0 | 3.7 / 14.1 | 4764 |
| dense_rag | llm | 0.745 [0.68, 0.82] | 1.000 | 0.510 | 0.125 [0.08, 0.18] | 0.228 | 0.188 [0.10, 0.29] | 0.210 [0.09, 0.39] | 0.605 | 0 | 4.1 / 18.9 | 4807 |
| no_router | llm | 0.816 [0.75, 0.88] | 1.000 | 0.367 | 0.165 [0.12, 0.21] | 0.355 | 0.268 [0.16, 0.39] | 0.370 [0.22, 0.54] | 0.652 | 0 | 5.2 / 16.5 | 4974 |
| no_multihop | llm | 0.857 [0.79, 0.92] | 1.000 | 0.286 | 0.178 [0.13, 0.23] | 0.331 | 0.304 [0.20, 0.42] | 0.349 [0.20, 0.54] | 0.524 | 0 | 3.7 / 13.0 | 4864 |
| no_verifier | llm | 0.759 [0.46, 0.97] | 0.600 | 0.082 | 0.202 [0.16, 0.25] | 0.429 | 0.348 [0.25, 0.45] | 0.284 [0.17, 0.42] | 0.443 | 2 | 2.8 / 8.1 | 4035 |
| full | llm_small | 0.735 [0.67, 0.80] | 1.000 | 0.531 | 0.089 [0.05, 0.14] | 0.147 | 0.134 [0.07, 0.20] | 0.393 [0.19, 0.59] | 0.643 | 0 | 3.8 / 9.1 | 2982 |

- **Baselines.** The full system has the highest abstention balanced accuracy (0.867 [0.80, 0.93]) vs BM25-only RAG 0.796
  [0.73, 0.86] and dense-only RAG 0.745 [0.68, 0.82]: it abstains on all 5 unanswerable queries like the baselines but
  wrongly abstains less often (0.265 vs 0.408 / 0.510). Token F1 and gold-figure recall are higher than both baselines as
  point estimates but the intervals overlap.
- **Ablation: no verifier.** Accepting every cited line answers 2 of the 5 unanswerable queries (abstain recall 0.60) and
  lowers citation precision (chunk 0.284 vs 0.324, doc 0.443 vs 0.500), while gold-figure recall rises (0.348 vs 0.268)
  because nothing is dropped. The verifier trades recall for grounded, abstaining answers.
- **Ablation: no router** (fixed hybrid weights, multi-hop kept): BA 0.816, false abstention 0.367 — worse than the full
  system on abstention, equal on gold-figure recall (0.268).
- **Ablation: no multi-hop**: BA 0.857, gold-figure recall 0.304 — not worse than the full system on test (intervals
  overlap); multi-hop retrieval is slightly better at Recall@3 (0.449 vs 0.418) but gives no measurable answer benefit.
- **Model size**: Qwen2.5-0.5B in the same pipeline: BA 0.735, false abstention 0.531, gold-figure recall 0.134, GPU peak
  2,982 MB vs 4,864 MB.
- Exact match is 0 for every system (free-form answers vs short references); token F1 is low for the same reason (the
  answers are full sentences; token recall is reported next to it).
- Caveat: only 5 unanswerable test queries, so abstain recall (1.00 for every system except no_verifier) rests on 5
  queries; the balanced-accuracy differences come mostly from false abstention on the 49 answerable queries.

## 4. Runtime on the 6 GB GPU (test, full system, 1.5B) — `eval_test.json`

Per stage, p50 / p95 ms: retrieve 73 / 2349 | r1_generate 1770 / 4556 | r1_verify 147 / 1425 | contradictions 30 / 113 | total 4217 / 13493. Retry rounds: 25 of 54 queries; median prompt
1217 tokens, 3.0 evidence chunks shown, median
19.7 generated tokens/s, GPU peak 4864 MB (of 6,144). Retrieval is fast
(BM25 5.5 ms, dense 30 ms, routed 51 ms, + multi-hop 70 ms p50); generation and NLI verification dominate. Latency varies
between runs of the same configuration (dev replicate: p50 3.9 s vs 4.5 s at identical outputs), so latency differences
under ~1 s are not meaningful. Dev per-stage figure: `reports/figures/latency_stages.png`.

## 5. Resource experiments (§G) — DEV only — `exp_summary_dev.md`, `reports/figures/`

Selection rule fixed before the sweeps: retrieval settings by Recall@8 then MRR@10; generation settings by abstention BA
then gold-figure recall; change only if better on the first, not worse on the second and within 6 GB; chunk size and
embedding model also need a gain >= 0.10 (a change would rebuild the T04 enrichment and invalidate T08-T10 tuning).
Experiment indexes were built in `data/sweep_index/`; `data/index` was hashed before and verified unchanged after every
experiment and after the test run (`data_index_check.json`: 32 / 32 files identical).

### LLM size (Qwen2.5 1.5B vs 0.5B, full system, tau 0.7)

| model | abstain BA | false abst. | gold-figure R | token F1 | cite prec. chunk | p50 / p95 s | generate p50 s | tok/s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 0.806 | 0.333 | 0.439 | 0.229 | 0.458 | 4.1 / 19.1 | 2.2 | 14.2 | 4976 |
| Qwen2.5-0.5B | 0.625 | 0.583 | 0.317 | 0.208 | 0.600 | 4.2 / 23.3 | 1.5 | 16.7 | 2979 |

Decision: **1.5B** (kept: no candidate beats the current value under the rule). Sources: `eval_dev.json`, `eval_dev_llm_small.json` (T10's own size comparison: `generation_dev.json`).

![model size](figures/model_size.png)

### Chunk size (TEXT documents re-chunked, CSV/JSON rows unchanged; retrieval only: BM25 + dense, no graph; 24 answerable dev queries)

Embedding model `sentence-transformers/all-MiniLM-L6-v2` reads at most 256 word pieces: 512-token chunks are truncated for the dense retriever (BM25 sees all of them).

| size / overlap | chunks | index MB | bm25 R@8 | dense R@8 | hybrid R@8 | routed R@8 | routed MRR@10 | routed nDCG@10 | routed ms p50 |
|---|---|---|---|---|---|---|---|---|---|
| 128 / 16 | 112556 | 407.0 | 0.729 | 0.646 | 0.750 | 0.688 | 0.483 | 0.517 | 44.0 |
| 256 / 32 | 109380 | 397.1 | 0.688 | 0.521 | 0.688 | 0.688 | 0.402 | 0.451 | 44.9 |
| 512 / 64 | 107950 | 392.5 | 0.708 | 0.479 | 0.688 | 0.688 | 0.416 | 0.462 | 43.2 |

Decision: **256** (kept: no candidate beats the current value under the rule). Source: `exp_chunk_size_dev.json`.

![chunk size](figures/chunk_size.png)

### Embedding model (dense index over the 3,323 TEXT chunks, 256 tokens; BM25 + graph over all chunks)

| model | dim | params M | max tokens | embed chunks/s | dense index MB | dense R@8 | dense MRR@10 | hybrid R@8 | routed R@8 | routed MRR@10 | dense ms p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | 384 | 22.7 | 256 | cached | 8.8 | 0.521 | 0.338 | 0.688 | 0.667 | 0.422 | 7.5 |
| BAAI/bge-small-en-v1.5 | 384 | 33.4 | 512 | 315.7 | 8.8 | 0.688 | 0.464 | 0.750 | 0.708 | 0.466 | 11.7 |

Decision: **sentence-transformers/all-MiniLM-L6-v2** (kept: no candidate beats the current value under the rule). Source: `exp_embedding_dev.json`. dense index over the TEXT chunks only (pdf/html) for both models; BM25 and graph over all chunks; 256-token chunks of the main store. bge-small is used without its query instruction prefix (v1.5 is documented to work without it). Gold items in CSV rows are reachable only through BM25/graph in both arms.

![embedding](figures/embedding.png)

### Exact (flat) vs approximate (HNSW M=32, efSearch=512) dense index, 109380 chunks

| index | file MB | dense R@8 | dense MRR@10 | routed R@8 | routed MRR@10 | dense ms p50 | routed ms p50 |
|---|---|---|---|---|---|---|---|
| flat | 160.2 | 0.521 | 0.338 | 0.667 | 0.443 | 32.3 | 49.0 |
| hnsw | 188.6 | 0.479 | 0.297 | 0.625 | 0.401 | 19.1 | 28.6 |

Reused T05 check (`flat_vs_hnsw_dev.json`, 16 older dev queries): top-8 overlap with exact search 0.9922 (min 0.875), index search 1.16 ms flat; HNSW build 9.32 s vs flat 0.81 s. efSearch sweep: 16: 0.55, 32: 0.56, 64: 0.73, 128: 0.86, 256: 0.93, 512: 0.99, 1024: 0.99.

Decision: **flat** (kept: no candidate beats the current value under the rule).

![hnsw](figures/hnsw_ef_search.png)

### Retrieval depth top-k (24 answerable dev queries)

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

![top-k](figures/top_k.png)

### Context length (evidence budget in LLM tokens; full system, 1.5B, top-k 8)

| max context tokens | chunks shown | prompt tokens (median) | abstain BA | gold-figure R | token F1 | p50 s | generate p50 s | GPU peak MB |
|---|---|---|---|---|---|---|---|---|
| 1024 | 3.0 | 1167.0 | 0.826 | 0.512 | 0.255 | 2.8 | 1.3 | 4446 |
| 4096 | 7.0 | 2194 | 0.806 | 0.439 | 0.229 | 4.1 | 2.2 | 4976 |

Decision: **1024** (changed: balanced_accuracy 0.806 -> 0.826 (gain +0.021), gold_figure_recall not worse).

![context](figures/context_length.png)

### Joint choice: top-k x context length (full system, 1.5B, tau 0.7)

The one-axis sweeps picked k=3 (at 2k context) and 4k context (at k=8), which pull in opposite directions, so all four combinations were measured and ranked by abstention balanced accuracy, gold-figure recall as tie-breaker; if the best two are within one query (BA step 1/(2x18) = 0.028), the lower-memory / lower-latency one is preferred (author's rule, set before the two combined runs).

| top-k | max context | chunks shown | prompt tokens | abstain BA [95% CI] | gold-figure R [95% CI] | token F1 [95% CI] | cite prec. chunk | p50 / p95 s | GPU peak MB | file |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 4096 | 8.0 | 2691 | 0.847 [0.74, 0.95] | 0.634 [0.42, 0.82] | 0.235 [0.16, 0.32] | 0.390 | 4.5 / 25.1 | 4976 | `eval_dev_k8ctx4096.json` |
| 3 | 4096 | 3.0 | 1196.5 | 0.847 [0.74, 0.95] | 0.585 [0.38, 0.79] | 0.289 [0.19, 0.39] | 0.500 | 3.6 / 12.7 | 4663 | `eval_dev_k3ctx4096.json` |
| 3 | 2048 | 3.0 | 1196.5 | 0.826 [0.71, 0.93] | 0.488 [0.27, 0.70] | 0.259 [0.16, 0.36] | 0.423 | 3.3 / 19.5 | 4511 | `eval_dev_k3.json` |
| 8 | 2048 | 7.0 | 2194 | 0.806 [0.69, 0.91] | 0.439 [0.23, 0.68] | 0.229 [0.15, 0.32] | 0.458 | 4.1 / 19.1 | 4976 | `eval_dev.json` |

Replicate: the earlier k=8 / 4096 run (`eval_dev_ctx4096.json`) gave BA 0.847, gold-figure R 0.634, p50 3.9 s; the re-run 0.847, 0.634, 4.5 s (greedy decoding: quality should repeat exactly, latency varies run to run).

Decision: **top_k 3, max_context_tokens 4096** — top two within one query (BA 0.847 vs 0.847, gap 0.000 <= 0.028): the lower-memory / lower-latency one is preferred (GPU peak 4663 MB, p50 3.6 s); without the one-query rule, BA + gold-figure tie-breaker would pick k=8, 4096 tokens.

### Final configuration (config.yaml)

| key | value in config.yaml | chosen by the rule | evidence |
|---|---|---|---|
| `models.llm` | `Qwen/Qwen2.5-1.5B-Instruct` | `Qwen/Qwen2.5-1.5B-Instruct` | `eval_dev.json`, `eval_dev_llm_small.json` |
| `chunking.size_tokens` | `256` | `256` | `exp_chunk_size_dev.json` |
| `retrieval.top_k` | `3` | `3` | `eval_dev.json`, `eval_dev_k3.json`, `eval_dev_k8ctx4096.json`, `eval_dev_k3ctx4096.json` |
| `models.embedding` | `sentence-transformers/all-MiniLM-L6-v2` | `sentence-transformers/all-MiniLM-L6-v2` | `exp_embedding_dev.json` |
| `retrieval.index_type` | `flat` | `flat` | `exp_index_dev.json`, `flat_vs_hnsw_dev.json` |
| `generation.max_context_tokens` | `4096` | `4096` | `eval_dev.json`, `eval_dev_k3.json`, `eval_dev_k8ctx4096.json`, `eval_dev_k3ctx4096.json` |

config.yaml matches every rule decision: **True**.

**Out-of-memory check:** no run ran out of memory. 4k context with the 1.5B LLM and the NLI model loaded peaks at 4,976 MB
(torch) on the 6 GB card; the 0.5B model needs 2,979 MB.

## 6. Verifier (T10, evaluated independently on `eval/verifier_claims.jsonl`) — `verifier.md`, `verifier_dev.md`

Test split, 30 claims, one run on the T10 freeze (hash 6eea91199c83e21b). Full verifier macro-F1 0.655 [0.48, 0.82] in the
primary full-chunk setting and 0.736 [0.56, 0.88] in the quote setting (dev 0.758 / 0.773). Every NLI-based variant beats
the LLM self-check (chunk: 0.647-0.711 vs 0.359 / 0.324; quote: 0.675-0.800 vs 0.532 / 0.231); on 30 claims the
intervals touch or overlap, so this is consistent rather than formally significant, and differences between the NLI
variants are not significant. Details and per-claim causes: `reports/failures.md` §A.

## 7. Failure analysis — `reports/failures.md`

Summary of the causes found (each with cases and numbers in the file):
1. **Retrieval depth** — top_k 3 (a dev tie broken by memory/latency) hides a gold chunk ranked 4-8 for 10 of 49 test
   queries (Recall@3 0.449 vs Recall@8 0.622); t005 answers a different quantity of the right lease sale.
2. **Verifier rejects correct, cited answers** — attribution copied from the question ("according to EIA's July 2024
   article", t003) fails name grounding; fact-sheet lines cannot be entailed by NLI (t022). 6 of the 13 false abstentions
   had a gold chunk among the 3 shown.
3. **Coverage needs literal words** — t026 (all facts right, "companies" not literally present) abstains; d037 on dev
   (literal "raised" over-covers) answers when it should abstain.
4. **Stock vs flow / event vs state** — NLI and the numeric check accept "19.1 GW new installations" as "total installed
   capacity" (t044) and miss "first power" vs "fully commissioned" (c051).
5. **Numeric rules did not generalise** (T10 verifier test: c012 currency, c057 year; full 0.655 vs 0.711 without the
   numeric check) and derived values cannot be supported (c058).
6. **Data cleaning** — PDF dehyphenation turned "year-on-year" into "yearon-year", so two verifier quotes (c059 / c060)
   were not located (no score changed).
7. **Small model, multi-hop** — the 1.5B model misreads years and invents a second figure instead of adding two (t034);
   the decomposer gave up on a bridge question (t035).
8. **Empty inferences section by design** — number-less inferences were 0 of 4 correct on dev, so they are dropped.

## 8. Recommendations

- Use top_k 8 (or 5) with the 4k context: on dev it ties k3 on abstention and has higher gold-figure recall (0.634 vs
  0.585), and on test 10 queries had their gold chunk at rank 4-8. (Not applied: this would be a change after the test run.)
- Strip source attributions ("according to X") from claims before name grounding; add a key-value / table-row entailment
  path instead of NLI for fact-sheet text.
- Make the coverage term rule accept entity answers for "which companies / who" questions; type the "how much" cue by its
  noun ("revenue" -> currency).
- Treat "new / added / installed in <year>" vs "total / cumulative" as different quantities in the numeric check; only
  call a number mismatched when the evidence states the same quantity.
- Keep the T03 dehyphenation for soft hyphens only (keep the hyphen when the joined word is not in a vocabulary).
- Larger test sets for both the verifier (30 claims) and unanswerable queries (5) before comparing variants.

## 9. Reproduce

```
python -m nlpinv.eval.run_eval                               # dev: retrieval + 6 systems (1.5B)
python -m nlpinv.eval.run_eval --llm llm_small --systems full --no-retrieval
python -m nlpinv.eval.run_eval --systems full --no-retrieval --set retrieval.top_k=3 --set generation.max_context_tokens=4096 --tag k3ctx4096
python -m nlpinv.eval.experiments index | embedding | chunks | check | summary
python -m nlpinv.eval.run_eval --freeze                      # then, once:
python -m nlpinv.eval.run_eval --final-test --llm both --small-systems full
python -m nlpinv.eval.verifier_eval --final-test             # T10 verifier (already run once)
```
