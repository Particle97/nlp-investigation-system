# Manual verification checklist

Run before submission. Tick a box only after you ran the check yourself. Each row maps to an exam clause.

## 0. Fresh-clone reproducibility (§6)
- [ ] New venv → install steps in README work without edits
- [ ] `pytest` passes
- [ ] `python -m nlpinv.ingest.build` builds the index from `data/raw/` with no errors

## A. Document processing (T03, T04)
- [x] ≥3 formats ingested (check counts per `fmt` in the store)
- [x] Open 3 random chunks: text is clean, metadata (doc_id, date, section) is right
- [x] Drop in a copied doc with a small edit → flagged as near-duplicate (synthetic P02 copy, 2.5% words edited: containment 0.90; real: P16 exact copy of P01, P15/P17 excerpts)
- [x] Classifier labels on 10 docs look right (note accuracy) (rule baseline: 5/10 on the printed sample, 26/35 = 0.743 leave-one-out; labels are AI-assigned)
- [x] Entities and relations on 3 chunks make sense (H12#1, P01#93, H03#2 inspected; relation precision 84/99 hand-judged, see reports/results/relations_dev.json)
- [x] Add one new doc → only it is processed (timing/log shows no full rebuild)

## B. Retrieval (T05, T06)
- [x] BM25 file uses no retrieval library; you can explain IDF and the k1/b terms (bm25.py imports only stdlib + numpy, grepped for rank_bm25/sklearn/whoosh/pyserini/elasticsearch/faiss; walked through idf/score/add/remove with the author; maths in docs/bm25_math.md)
- [ ] Exact-term query (e.g. a project name or number) → router picks lexical
- [ ] Paraphrased query → router picks dense
- [ ] "in 2023…" query → temporal filter applied
- [ ] "Who operates / is connected to X" → graph/relation retriever used

## C. Transformers (T07)
- [ ] Fine-tuned model beats baseline on held-out data (table in reports/)
- [ ] 3 tasks visibly used: intent, NER, NLI/contradiction
- [ ] Train data has no overlap with eval/test.jsonl (run the overlap check)

## D. Multi-hop (T08)
- [ ] One multi-hop query: trace shows sub-queries and evidence from ≥2 docs
- [ ] Ablation: single-shot retrieval answers it worse

## E. Contradictions (T09)
- [ ] One true contradiction is flagged as `genuine`
- [ ] One period difference (2023 vs 2024) is NOT flagged as genuine
- [ ] Output shows the 5 sections separately; each fact has doc_id#chunk citations that open to the right text

## F. Verification (T10)
- [ ] Question with no answer in corpus → system abstains
- [ ] Verifier metrics (precision/recall on `eval/verifier_claims.jsonl`) are in reports/
- [ ] Verifier uses NLI/coverage, not just an LLM self-check

## G. Optimisation (T11)
- [ ] Tables/plots for: model size, chunk size, top-k, embedding model, flat vs HNSW, context length, latency
- [ ] Final config.yaml values match the chosen config in the report

## Evaluation (T11)
- [ ] test.jsonl has ≥50 queries; spot-check 5 reference answers against the source docs yourself
- [ ] Tuning used dev.jsonl only
- [ ] Retrieval metrics (Recall@k, MRR/nDCG) + answer metrics + baseline + ≥1 ablation + runtime reported
- [ ] Failure analysis lists ≥5 real failures with causes

## UI & deliverables (T12)
- [ ] Upload a new PDF in the app → it becomes searchable
- [ ] Ask an unseen query; inspect evidence; switch/compare retrieval strategies side by side
- [ ] README: install, build, run app, run eval
- [x] `docs/DATASET.md`: provenance, scope, limitations, licences
- [ ] Report: architecture, rationale, baselines, ablation, failures, recommendations
- [ ] `docs/AI_USAGE.md` complete; every number in report traceable to a results file
- [ ] You can explain each component in your own words (BM25 math, embeddings, NLI, RRF, LoRA/fine-tuning)
