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
- [x] Exact-term query (e.g. a project name or number) → router picks lexical ("Coastal Virginia Offshore Wind 2,587 MW": intent exact, weights bm25 1.0 / dense 0.5 / graph 0.25, top hit P02#101 = CVOW row of the DOE project table)
- [x] Paraphrased query → router picks dense ("How do planners keep sea-based power links from harming ocean wildlife?": intent semantic, weights dense 1.0 / bm25 0.5 / graph 0.25, top hit P11#78 on vessel collisions with fish, mammals and seabirds)
- [x] "in 2023…" query → temporal filter applied ("How much offshore wind capacity did Europe install in 2023?": intent temporal, filters period [2023] in boost mode, weights dense 1.0 / bm25 0.75 / graph 0.25, top hits P06 = WindEurope 2023 statistics)
- [x] "Who operates / is connected to X" → graph/relation retriever used ("Who operates Hornsea 2?": intent relational (+ exact secondary), weights graph 1.125 / bm25 1.0 / dense 0.75, top hits H12#0, H12#1, P14#1 = Hornsea 2 transmission docs)

## C. Transformers (T07)
- [x] Fine-tuned model beats baseline on held-out data (table in reports/) — 2026-12-13, `python -m nlpinv.nlu.experiments`, reports/results/intent.md: the selected full-FT all-MiniLM-L12-v2 beats both TF-IDF+LR and the T06 rules on validation (acc/macro-F1 0.973/0.970 vs 0.743/0.737 and 0.460/0.406), dev (0.744/0.802 vs 0.538/0.503 and 0.538/0.537) and the paraphrase eval set (0.860/0.864 vs 0.760/0.759 and 0.460/0.379); fine-tuned = mean of 3 seeds. Caveat: all intent data AI-drafted
- [ ] 3 tasks visibly used: intent, NER, NLI/contradiction
- [x] Train data has no overlap with eval/test.jsonl (run the overlap check) — 2026-12-13, `python -m nlpinv.nlu.overlap` (also in pytest): training queries vs dev/test pass (max Jaccard 0.45, trigram 0.57, cosine 0.89; reports/results/intent_overlap.json)

## D. Multi-hop (T08)
- [x] One multi-hop query: trace shows sub-queries and evidence from ≥2 docs (d012, rules: sub-queries "Europe's new wind installations in 2022?" / "... in 2023?", merged evidence from H06, H07, P05, P06 with per-hop provenance, gold P06#5 via hop 2; bridge demo "What other projects does the company that develops Hornsea 2 develop?": hop 1 -> Orsted via the stored develops relation in H12#1, hop 2 -> H03 Orsted projects, evidence from H12, P14, H03. Dev has only 3 queries needing 2 docs (d012-d014) and no strategy retrieves 2 gold docs on any of them; bridge demonstrated, not evaluated. reports/results/multihop_dev.md)
- [x] Ablation: single-shot retrieval answers it worse (d012: rules multi-hop Recall@8 0.5 vs single-shot routed 0.0 and hybrid 0.0; per-hop ablation: without hop 2 Recall@8 drops to 0.0, so hop 2 is needed. Dev has only 3 queries needing 2 docs; d013/d014 show no gain (vocabulary mismatch, conflict question), see docs/tickets/T08.md. reports/results/multihop_dev.md)

## E. Contradictions (T09)
- [ ] One true contradiction is flagged as `genuine`
- [ ] One period difference (2023 vs 2024) is NOT flagged as genuine
- [ ] Output shows the 5 sections separately; each fact has doc_id#chunk citations that open to the right text

## F. Verification (T10)
- [x] Question with no answer in corpus → system abstains (dev, 1.5B, tau 0.7: 17/18 unanswerable queries abstained, abstain recall 0.94, balanced accuracy 0.81; the miss d037 is answered via the "how much" vs "revenue" cue precedence, recorded in T10.md; reports/results/generation_dev.md. Dev fit, test in T11)
- [x] Verifier metrics (precision/recall on `eval/verifier_claims.jsonl`) are in reports/ (test split, one-time `--final-test` on freeze hash 6eea91199c83e21b: full verifier macro-F1 0.655 [95% CI 0.48, 0.82] in the primary full-chunk setting, 0.736 [0.56, 0.88] in the quote setting; per-label P/R/F1 for all systems in reports/results/verifier.csv and verifier.json; dev in reports/results/verifier_dev.md)
- [x] Verifier uses NLI/coverage, not just an LLM self-check (numeric check + NLI on unit-normalised text + name/year grounding; coverage-based retry/abstain. Dev macro-F1, chunk setting: full verifier 0.758 vs LLM self-check 0.309 (1.5B) / 0.302 (0.5B); reports/results/verifier_dev.md)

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
