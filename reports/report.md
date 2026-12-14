# Intelligent Multi-Document Investigation System: technical report

Domain: sustainability, renewable energy and grid transition (offshore wind and grid integration, UK / EU / US,
2020-2024).

> **Authorship.** The prose of this report was drafted by an AI assistant (Claude Code) from the repository, its tickets
> and its result files, then reviewed and edited by the author (see `docs/AI_USAGE.md`). **Every number is read from a
> file in [`reports/results/`](results/) (named next to it) produced by a script in this repo.** Tuning used
> `eval/dev.jsonl` only. `eval/test.jsonl` was read once, by
> `python -m nlpinv.eval.run_eval --final-test --llm both --small-systems full`, on the frozen configuration
> ([`final_freeze.json`](results/final_freeze.json): hash `cb7a9935e1d477ed`, git `25bf306`). Nothing was re-run on
> test for this report.

## Summary

The system answers questions over a mixed corpus of 35 PDF, HTML and CSV files. Its output has five separate sections:
supported facts, conflicting evidence, inferences, missing information and uncertainty. Every claim carries a
`doc_id#chunk` citation. Retrieval combines a from-scratch BM25, dense MiniLM embeddings and an entity/relation graph,
fused by reciprocal-rank fusion. A rule router chooses the weights per query. A fine-tuned MiniLM intent classifier and
rule cues decide when to decompose a question into hops. A local Qwen2.5-1.5B model writes cited statements. A verifier
keeps only statements supported by numeric checks, NLI entailment and name/year grounding of their own cited chunks.
Differing figures are classified as genuine contradictions or explained differences (period, entity, scope,
terminology).

On the 54-query test set the full system has the best abstention balanced accuracy: 0.867 [0.80, 0.93], against 0.796
for BM25-only RAG and 0.745 for dense-only RAG ([`eval_test.json`](results/eval_test.json)). It also has the best
Recall@3 (0.449) and Recall@8 (0.622). Answer token F1 (0.174) and gold-figure recall (0.268) are low. The main causes
are retrieval depth at top-k 3 and a verifier that rejects some correct, cited statements (§10).

## 1. Problem, corpus and evaluation data

The task is investigation across documents, not single-passage QA. The same facts appear in several sources (US DOE
market reports, EIA, IRENA, WindEurope, ENTSO-E, Ofgem, DESNZ, Ember, OWID, NESO), in different years, units and
formats. The corpus was chosen to overlap on purpose, with shared projects (Hornsea 2, Vineyard Wind, South Fork) and
shared years, so that multi-hop questions and conflicts occur naturally (`docs/DATASET.md`).

- **Documents:** 35 files (17 PDF, 9 HTML, 9 CSV). Each has a provenance row in `data/sources.csv` (URL, licence,
  publisher, date). 25 are committed and 10 with restrictive licences are fetched locally (`docs/DATASET.md`).
- **Chunks (256 tokens), two counts** ([`chunk_counts.json`](results/chunk_counts.json),
  `python -m nlpinv.ingest.counts`):
  - *stored*: 109,735 = 3,323 PDF/HTML text + 106,412 CSV row chunks. This is every chunk in `store.jsonl` and the
    total that `python -m nlpinv.ingest.build` logs.
  - *indexed*: 109,380 = 2,968 text + 106,412 rows. This is what BM25, dense and graph retrieval and the app see. The
    difference is the 355 chunks of P16, an exact duplicate of P01 (`duplicate_of`), which are excluded so evidence is
    not double-counted. The near-duplicate excerpts P15 and P17 are kept. The dense index holds 109,380 ids, and the
    T11 experiments report the same indexed total ([`exp_chunk_size_dev.json`](results/exp_chunk_size_dev.json),
    [`exp_embedding_dev.json`](results/exp_embedding_dev.json): `chunks_all` 109380, `chunks_text_in_dense` 2968).
- **Evaluation data:** `eval/dev.jsonl` (42 queries, 24 answerable) for all tuning. `eval/test.jsonl` (54 queries, 49
  answerable over 6 types, 5 unanswerable) was used once. `eval/verifier_claims.jsonl` has 61 dev and 30 test claims
  for the verifier. All were AI-drafted and reviewed item by item by the author. The author also spot-checked 5 test
  reference answers against the sources (5/5 correct, `reports/spotcheck_test.md`). Intent training data
  (`data/train/intent.jsonl`) passes the overlap check against dev and test
  ([`intent_overlap.json`](results/intent_overlap.json)).

## 2. Architecture

![Architecture](figures/architecture.png)

*The PNG is rendered from the Mermaid source below (also in `figures/architecture.mmd`) by `python scripts/render_mermaid.py`.*

```mermaid
flowchart TD
  subgraph Offline["Offline / incremental (python -m nlpinv.ingest.build, or Upload in the app)"]
    RAW["data/raw<br/>PDF · HTML · CSV · JSON · TXT"] --> PARSE["T03 parse + clean<br/>(pypdf, bs4, pandas)"]
    PARSE --> CHUNK["T03 chunk 256/32 tokens<br/>CSV rows packed · period per chunk"]
    CHUNK --> STORE[("store.jsonl<br/>sha256 per file:<br/>only new/changed files")]
    STORE --> ENR["T04 enrich: doc type · dedup ·<br/>NER (BERT) + quantities/dates · relations (spaCy)"]
    ENR --> STORE
    STORE --> IDX["T05 indexes: BM25 (from scratch) ·<br/>dense MiniLM + FAISS flat · entity/relation graph"]
  end
  subgraph Online["Per question (app.py / python -m nlpinv.reasoning.answer)"]
    Q["question"] --> ROUTE["T06 router: rule intent + cues →<br/>retriever weights, year filter"]
    Q --> INT["T07 fine-tuned intent classifier<br/>(MiniLM-L12)"]
    INT --> MH
    ROUTE --> MH["T08 multi-hop: detect → decompose (LLM, rules fallback)<br/>→ retrieve per hop → merge"]
    IDX --> MH
    MH --> GEN["T10 generate cited statements<br/>(Qwen2.5-1.5B, top-k 3, 4k context)"]
    GEN --> VER["T10 verify each statement vs its cited chunks:<br/>numbers · NLI (DeBERTa-v3) · name/year grounding"]
    VER --> COV{"coverage ≥ τ 0.7?"}
    COV -- no --> RETRY["one extra retrieval round"] --> GEN
    COV -- yes / after retry --> CON["T09 contradictions on the evidence:<br/>atomic claims → pair → kind + NLI"]
    CON --> ANS["Answer: 5 sections<br/>+ doc_id#chunk citations + trace"]
  end
```

Modules communicate only through the dataclasses in `src/nlpinv/schema.py` (`Document`, `Chunk`, `Hit`, `Claim`,
`Answer`). All tunables (chunk size, k, model names, index type, thresholds) are in `config.yaml`. Every model is
loaded and cached in one place (`src/nlpinv/models.py`), so on the 6 GB GPU the app holds one pipeline and one LLM at
a time.

## 3. Design rationale

### 3.1 Preprocessing (T03)
- **Format-specific parsing, one chunk format.** PDFs (`pypdf`) are cleaned of repeated headers and footers,
  line-break hyphens and private-use glyphs. HTML (`beautifulsoup4`) is stripped of navigation menus and split at
  h1-h3 so chunks follow sections. CSV/JSON rows are packed into row chunks that keep the column names, so a figure in
  a table is still retrievable by its label.
- **256-token chunks with 32 overlap, counted with the embedding tokenizer.** 256 is the input limit of
  all-MiniLM-L6-v2. The T03 build first used a word-count estimate, which left most chunks over that limit. The build
  now fails loudly if the real tokenizer is missing (`chunking.require_exact_tokenizer`). The §G sweep found no reason
  to change the size: 128 and 512 tokens give the same routed Recall@8 on dev
  ([`exp_chunk_size_dev.json`](results/exp_chunk_size_dev.json), §8).
- **Period per chunk.** Each chunk gets the reporting period it mentions, falling back to the document date. Temporal
  questions use it as a year filter (boost mode), and T09 uses it to tell period differences from contradictions.
- **Incremental store.** Each file is keyed by its sha256 and the parameter fingerprint. A build processes only new or
  changed files and syncs the indexes. The app's upload uses exactly this path, so an uploaded PDF is parsed,
  enriched and indexed without a full rebuild (`docs/APP_CHECKLIST.md`).

### 3.2 Representation and enrichment (T04)
- **NER:** `dslim/bert-base-NER` (a transformer, one of the three transformer tasks) with a score cut-off of 0.9, picked
  on 30 hand-labelled dev chunks: precision 0.652, recall 0.754 ([`ner_dev.json`](results/ner_dev.json); gold is
  incomplete in bibliography chunks, so precision is understated). Rule layers add projects from an alias list and
  parse QUANTITY / PERCENT / DATE values with units into normalised numbers. Verification and contradiction
  detection build on these numbers.
- **Relations:** dependency-parse rules (spaCy) extract triples such as `capacity`, `develops`, `located_in` and `owns` for the graph retriever. Precision of every triple the final rules produce is 84 / 99 = 0.848, judged by hand
  ([`relations_dev.json`](results/relations_dev.json)). Recall was not measured.
- **Document type and duplicates:** a metadata rule (format and publisher) beats an embedding kNN classifier on 35
  documents in leave-one-out (0.743 vs 0.629, [`doc_type_loo.json`](results/doc_type_loo.json)), so the rule is used.
  Exact duplicates are excluded from the indexes. Near-duplicate excerpts are kept, but flagged so that evidence is
  not double-counted.

### 3.3 Retrieval (T05, T06)
- **BM25 from scratch** (`retrieval/bm25.py`, numpy and stdlib only). The maths is in `docs/bm25_math.md`. It is the
  strongest single retriever here, because most questions name figures, projects and years that must match exactly
  (test Recall@3 0.418 vs dense 0.316, §5).
- **Dense:** all-MiniLM-L6-v2 with an exact FAISS flat index. HNSW was faster but lost recall on dev (routed Recall@8
  0.625 vs 0.667, [`exp_index_dev.json`](results/exp_index_dev.json)), and at 109k chunks exact search is fast enough.
  bge-small had higher dense recall on dev but did not pass the pre-set gain rule for a change that would invalidate
  the downstream tuning (§8).
- **Graph:** chunks linked by canonical entities and relation triples, for "who operates / develops / where" questions.
- **Fusion and routing:** weighted reciprocal-rank fusion (k = 60). The router turns cues in the question (quoted
  strings, codes, numbers, years, relation words, entities) into an intent and per-retriever weights: exact → BM25
  heavy, semantic → dense heavy, temporal → year boost, relational → graph heavy. The weights are hand-set priors,
  frozen before any test result. On test, routing gives the best abstention BA of the ablations: no router 0.816 vs
  full 0.867 (§6).

### 3.4 Transformer fine-tuning (T07)
The intent classifier is all-MiniLM-L12-v2 with full fine-tuning (mean of 3 seeds), selected on a validation split of
AI-drafted training queries. It beats TF-IDF + logistic regression and the T06 rules on validation (macro-F1 0.970 vs
0.737 / 0.406), on dev (0.802 vs 0.503 / 0.537) and on a paraphrase set (0.864 vs 0.759 / 0.379). LoRA reached a
similar validation score with 149k instead of 33M trainable parameters but generalised worse to dev (0.727)
([`intent.md`](results/intent.md)). Where it is used: its `multihop` label is one of the T08 detection signals. The
router keeps the rule intent (`retrieval.router.intent_source: rules`), because the rules expose interpretable cues
(years, relation words) that also drive the year filter. The app shows both labels side by side.

### 3.5 Multi-hop reasoning (T08)
Detection (intent model plus rule cues such as two years or "and" clauses) triggers decomposition into at most 3
sub-questions by the LLM, falling back to rules. Each hop is retrieved separately and merged by interleaving ranks, and
per-hop provenance is kept in the trace. A sub-question must bring a document that hop 0 did not, otherwise the
system falls back to single-shot. On dev d012 (2022 vs 2023 installations) multi-hop reaches Recall@8 0.5 where
single-shot gets 0.0 ([`multihop_dev.md`](results/multihop_dev.md)). Dev has only 3 questions that need two documents,
and on test the no-multi-hop ablation is not worse (§6). The evidence for multi-hop is therefore a case, not a trend.

### 3.6 Contradiction detection (T09)
Numbers in the evidence become atomic claims (value, unit, subject, period, qualifiers). Claims that answer the same
question are paired and classified in order: **period** (different reporting periods), **entity** (different subjects
or regions), **scope** (different qualifiers, e.g. offshore vs total, additions vs cumulative), **terminology** (the
same value written differently), else **genuine**. A cross-encoder NLI score is attached as supporting evidence, not
used as the decision. On 20 labelled dev pairs the rules reach 5-way accuracy 0.95 vs 0.15 for an NLI-only baseline
([`contradictions_dev.md`](results/contradictions_dev.md)). That is a fit on dev, not a held-out score: the first run
scored 0.75, and only 3 of the pairs are genuine. The design reason for rules first is that NLI scores "19.1 GW (2022)
vs 18.3 GW (2023)" as a contradiction, while an investigator needs it labelled as a period difference.

### 3.7 Generation and self-verification (T10)
- **Generation:** Qwen2.5-1.5B-Instruct, greedy decoding, 4k-token evidence budget. Chunks are shown with numbered ids
  and the model must cite them. 1.5B was kept over 0.5B on dev (abstention BA 0.806 vs 0.625) at a GPU peak of
  4,976 MB on the 6 GB card ([`exp_summary_dev.md`](results/exp_summary_dev.md)).
- **Verification is more than "ask the LLM":** each statement is checked against its own cited chunks by (1) a
  numeric check of every figure and unit, (2) NLI entailment with `cross-encoder/nli-deberta-v3-small` on unit-normalised
  premise sentences, and (3) grounding of names and years. A coverage check then asks whether the verified statements
  answer every aspect of the question. Below τ = 0.7 one extra retrieval round runs, and if coverage is still low the
  system abstains and lists what is missing. On the dev claims this verifier scores macro-F1 0.758 against 0.309 for
  an LLM self-check ([`verifier_dev.md`](results/verifier_dev.md)). On the 30 test claims it scores 0.655 [0.48, 0.82]
  (§9).
- **Five sections:** supported facts (verified), conflicting evidence (T09), inferences (statements whose figures and
  names occur in the cited evidence but are not stated as written, plus derived differences), missing information
  (uncovered aspects) and uncertainty (abstention, dropped statements, weak entailment, unconfirmed conflicts).

### 3.8 Application (T12)
`app.py` (Streamlit) has five tabs. **Answer** shows the five sections, and each citation opens a popover with the
chunk text, document metadata and NER highlights. **Trace** shows the router intent next to the fine-tuned
classifier's label and probabilities, the multi-hop hops, every retrieval call, per-claim verifier labels with
entailment/contradiction scores, coverage, T09 counts, the entities in the evidence, and timings. **Compare
strategies** runs BM25, dense, graph, hybrid and adaptive side by side. **Contradiction check** runs T09 on chosen
chunks or two named claims. **Documents** lists the documents. Uploads go through the same incremental build as the
CLI. To keep the reported data untouched, the app can run on a sandbox copy
(`python -m nlpinv.app_sandbox` copies the data, runs the app on the copy and deletes it afterwards), and a hash check shows that the main `data/raw`, `data/index` and
`data/sources.csv` are byte-identical before and after an app session
([`app_smoke_hash_compare.json`](results/app_smoke_hash_compare.json)).

## 4. Evaluation setup

- Corpus: 109,380 indexed chunks (2,968 PDF/HTML text + 106,412 CSV rows; 109,735 stored, incl. the 355 chunks of the duplicate P16; `chunk_counts.json`), 256-token chunks, MiniLM-L6 embeddings,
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

## 5. Retrieval on test (49 answerable queries) — `eval_test.json`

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

## 6. Answers on test — baselines and ablations — `eval_test.json`, `eval_test_per_query.csv`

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

## 7. Runtime on the 6 GB GPU (test, full system, 1.5B) — `eval_test.json`

Per stage, p50 / p95 ms: retrieve 73 / 2349 | r1_generate 1770 / 4556 | r1_verify 147 / 1425 | contradictions 30 / 113 | total 4217 / 13493. Retry rounds: 25 of 54 queries; median prompt
1217 tokens, 3.0 evidence chunks shown, median
19.7 generated tokens/s, GPU peak 4864 MB (of 6,144). Retrieval is fast
(BM25 5.5 ms, dense 30 ms, routed 51 ms, + multi-hop 70 ms p50); generation and NLI verification dominate. Latency varies
between runs of the same configuration (dev replicate: p50 3.9 s vs 4.5 s at identical outputs), so latency differences
under ~1 s are not meaningful. Dev per-stage figure: `reports/figures/latency_stages.png`.

## 8. Resource experiments (§G) — DEV only — `exp_summary_dev.md`, `reports/figures/`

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

### Embedding model (dense index over the 2,968 indexed TEXT chunks, 256 tokens; BM25 + graph over all chunks)

(`exp_embedding_dev.json`: `chunks_text_in_dense` 2968. The heading of `exp_summary_dev.md` says 3,323, the *stored* text count including the duplicate P16. That label is hardcoded in `eval/summary.py` and was left unchanged.)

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

## 9. Verifier (T10, evaluated independently on `eval/verifier_claims.jsonl`) — `verifier.md`, `verifier_dev.md`

Test split, 30 claims, one run on the T10 freeze (hash 6eea91199c83e21b). Full verifier macro-F1 0.655 [0.48, 0.82] in the
primary full-chunk setting and 0.736 [0.56, 0.88] in the quote setting (dev 0.758 / 0.773). Every NLI-based variant beats
the LLM self-check (chunk: 0.647-0.711 vs 0.359 / 0.324; quote: 0.675-0.800 vs 0.532 / 0.231); on 30 claims the
intervals touch or overlap, so this is consistent rather than formally significant, and differences between the NLI
variants are not significant. Details and per-claim causes: `reports/failures.md` §A.

## 10. Failure analysis — `reports/failures.md`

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
9. **Seen in the app (qualitative, unseen queries; `docs/APP_CHECKLIST.md`)** — (a) two IRENA highlights editions give
   solar and hydro/wind totals for consecutive years in sentences that do not name the year, and T09 labels them
   `genuine` instead of `period` (same cause as the d012 case in `contradictions_demo.md`; the uncertainty section says
   a period difference is not excluded); (b) "Who operates Hornsea 2?" returns the owner of the *transmission link*
   (Ofgem press release) as the operator of the wind farm, and NLI entails it, because the sentence links the two; (c)
   a question with two asks ("what capacity … and who develops it?") was answered on the first ask only, and coverage
   did not list the second as missing; (d) for "what capacity do different sources give for Hornsea 2?" both sources of
   the known 1,386 MW vs 1,386 GW unit slip are retrieved, but question-guided pairing does not compare those two
   values, so the genuine conflict is found only when the two claims are compared directly (Contradiction check tab);
   (e) "How much offshore wind capacity did Europe install in 2023?" (author's app check, details in `failures.md` §C1):
   the supported facts give 18.3 GW [H07#2], which is all wind (onshore + offshore), and 21 GW [P05#78], which is an
   outlook figure, while the correct 3.8 GW offshore figure [P06#26] appears only under conflicting evidence, labelled `scope`. T09 sees the
   offshore-vs-total qualifier, but the verifier does not: the same stock-vs-flow / scope blind spot as B4 (t044).

## 11. Recommendations

- Use top_k 8 (or 5) with the 4k context: on dev it ties k3 on abstention and has higher gold-figure recall (0.634 vs
  0.585), and on test 10 queries had their gold chunk at rank 4-8. (Not applied: this would be a change after the test run.)
- Strip source attributions ("according to X") from claims before name grounding; add a key-value / table-row entailment
  path instead of NLI for fact-sheet text.
- Make the coverage term rule accept entity answers for "which companies / who" questions; type the "how much" cue by its
  noun ("revenue" -> currency).
- Treat "new / added / installed in <year>" vs "total / cumulative" as different quantities in the numeric check; only
  call a number mismatched when the evidence states the same quantity.
- Let the verifier use T09's claim slots: reject a supported fact when its scope qualifiers (offshore vs total, outlook vs
  installed) differ from the question's, instead of only reporting the difference under conflicting evidence (§10 item 9e).
- Keep the T03 dehyphenation for soft hyphens only (keep the hyphen when the joined word is not in a vocabulary).
- Larger test sets for both the verifier (30 claims) and unanswerable queries (5) before comparing variants.

## 12. Reproduce

```
python -m nlpinv.eval.run_eval                               # dev: retrieval + 6 systems (1.5B)
python -m nlpinv.eval.run_eval --llm llm_small --systems full --no-retrieval
python -m nlpinv.eval.run_eval --systems full --no-retrieval --set retrieval.top_k=3 --set generation.max_context_tokens=4096 --tag k3ctx4096
python -m nlpinv.eval.experiments index | embedding | chunks | check | summary
python -m nlpinv.eval.run_eval --freeze                      # then, once:
python -m nlpinv.eval.run_eval --final-test --llm both --small-systems full
python -m nlpinv.eval.verifier_eval --final-test             # T10 verifier (already run once)
python -m nlpinv.app_support sandbox data/app_sandbox        # app on a copy of the data
streamlit run app.py -- --config data/app_sandbox/config.yaml
```

## 13. Limitations

- **Small evaluation sets.** 49 answerable and 5 unanswerable test queries, 30 test verifier claims and 20 dev
  contradiction pairs (3 genuine). Most differences between ablations sit inside overlapping 95% intervals (§6, §9), so
  they are consistent with the design rather than proven by it. T09 accuracy is a dev fit, not a held-out score.
- **AI-drafted labels.** Eval queries, verifier claims, intent training data, NER/relation gold and document-type labels
  were drafted by an AI assistant and reviewed by the author. They were not produced by independent annotators. Scores
  that depend on them (intent, NER, relations, document type) may be optimistic, and they share the drafting model's
  blind spots.
- **Narrow corpus.** 35 documents on offshore wind and grid integration, mostly 2022-2024 statistics and market
  reports, dominated in chunk count by CSV rows. Behaviour on long narrative text, scanned PDFs or other domains is
  untested. Ten sources have restrictive licences and are fetched locally, not redistributed.
- **Precision-first answers.** With top-k 3 and a strict verifier the system has a false-abstention rate of 0.265 on answerable
  test questions (§6). Token F1 is low (0.174), partly because the answers are full
  sentences and the references are short.
- **Rules where data was scarce.** The router weights, the T09 classifier and parts of the verifier are hand-written
  rules tuned on dev. They are interpretable but brittle on phrasings they were not written for: period words missing
  from the sentence, attribution phrases, stock vs flow quantities (§10).
- **Period differences without a stated year.** When neither sentence names its year, T09 cannot tell a period
  difference from a contradiction and may say "genuine". The uncertainty section then warns that a period difference
  is not excluded (§10, item 9).
- **Hardware.** Everything runs locally on a 6 GB laptop GPU. That is why the LLM is a 1.5B model, and a stronger
  generator was not evaluated.

## 14. References

- Robertson, S., Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in
  Information Retrieval 3(4).
- Reimers, N., Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
- Wang, W. et al. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained
  Transformers.* NeurIPS. (all-MiniLM-L6-v2 / L12-v2 checkpoints from sentence-transformers.)
- Johnson, J., Douze, M., Jégou, H. (2019). *Billion-scale similarity search with GPUs.* IEEE Trans. Big Data (FAISS).
- Malkov, Y., Yashunin, D. (2018). *Efficient and robust approximate nearest neighbor search using Hierarchical
  Navigable Small World graphs.* IEEE TPAMI.
- Cormack, G., Clarke, C., Büttcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual rank
  learning methods.* SIGIR.
- Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL.
  (NER model `dslim/bert-base-NER`, fine-tuned on CoNLL-2003: Tjong Kim Sang, De Meulder, 2003.)
- He, P., Gao, J., Chen, W. (2021). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with
  Gradient-Disentangled Embedding Sharing.* (NLI cross-encoder `cross-encoder/nli-deberta-v3-small`, trained on SNLI
  and MultiNLI.)
- Hu, E. et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
- Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115.
- Honnibal, M., Montani, I. et al. *spaCy: Industrial-strength Natural Language Processing in Python* (`en_core_web_sm`).
- Data sources: see `data/sources.csv` and `docs/DATASET.md` (publisher, URL, licence and date for each of the 35 files).
