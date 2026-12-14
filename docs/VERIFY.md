# Manual verification checklist

Run before submission. Tick a box only after you ran the check yourself. Each row maps to an exam clause.

## 0. Fresh-clone reproducibility (§6)
- [ ] New venv → install steps in README work without edits
- [ ] `pytest` passes
- [x] `python -m nlpinv.ingest.build` builds the index from `data/raw/` with no errors — 2026-12-14, Claude's fresh-clone run (clone of t12-app, new venv, README install steps; the 10 restrictive-licence files copied from the local data/raw instead of fetch_sources.py): exit 0 in 478 s, 35 new docs, 109,735 stored chunks, no ERROR lines (5 pypdf "form XObject" warnings); store.jsonl byte-identical to data/index, bm25.pkl identical in content (reports/results/bm25_fresh_vs_main.json). Recorded in docs/AI_USAGE.md (T12)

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
- [x] 3 tasks visibly used: intent, NER, NLI/contradiction — 2026-12-14, author in the app (sandbox, `python -m nlpinv.app_sandbox`), "How much offshore wind capacity did Europe install in 2023?": Trace tab shows the intent (router and fine-tuned classifier both temporal), NER entities in the evidence and per-claim NLI verifier scores; NLI contradiction scores on every Conflicting-evidence finding
- [x] Train data has no overlap with eval/test.jsonl (run the overlap check) — 2026-12-13, `python -m nlpinv.nlu.overlap` (also in pytest): training queries vs dev/test pass (max Jaccard 0.45, trigram 0.57, cosine 0.89; reports/results/intent_overlap.json)

## D. Multi-hop (T08)
- [x] One multi-hop query: trace shows sub-queries and evidence from ≥2 docs (d012, rules: sub-queries "Europe's new wind installations in 2022?" / "... in 2023?", merged evidence from H06, H07, P05, P06 with per-hop provenance, gold P06#5 via hop 2; bridge demo "What other projects does the company that develops Hornsea 2 develop?": hop 1 -> Orsted via the stored develops relation in H12#1, hop 2 -> H03 Orsted projects, evidence from H12, P14, H03. Dev has only 3 queries needing 2 docs (d012-d014) and no strategy retrieves 2 gold docs on any of them; bridge demonstrated, not evaluated. reports/results/multihop_dev.md)
- [x] Ablation: single-shot retrieval answers it worse (d012: rules multi-hop Recall@8 0.5 vs single-shot routed 0.0 and hybrid 0.0; per-hop ablation: without hop 2 Recall@8 drops to 0.0, so hop 2 is needed. Dev has only 3 queries needing 2 docs; d013/d014 show no gain (vocabulary mismatch, conflict question), see docs/tickets/T08.md. reports/results/multihop_dev.md)

## E. Contradictions (T09)
- [x] One true contradiction is flagged as `genuine` — 2026-12-14, author, app Contradiction check: `P05#24|1,386 MW ; P11#40|1,386 GW` → GENUINE, NLI contradiction 0.98, unit-slip note (two named claims, as `contradiction_demo --pair`; no end-to-end query tried produced a correct genuine label, docs/APP_CHECKLIST.md)
- [x] One period difference (2023 vs 2024) is NOT flagged as genuine — 2026-12-14, author, app Contradiction check: `P19#0|3 870 GW ; P09#0|4 448 GW` → period (end of 2023 vs end of 2024); also in an uploaded IRENA 2026 highlights PDF the 2024 vs 2025 figures were labelled period. Known failure: other year-on-year pairs whose sentences name no year can be labelled genuine (report §10 item 9)
- [x] Output shows the 5 sections separately; each fact has doc_id#chunk citations that open to the right text — 2026-12-14, author, app Answer tab, "How much offshore wind capacity did Europe install in 2023?": 5 separate sections, citations open the right chunks (the answer content itself is a failure case: report §10 item 9e)

## F. Verification (T10)
- [x] Question with no answer in corpus → system abstains (dev, 1.5B, tau 0.7: 17/18 unanswerable queries abstained, abstain recall 0.94, balanced accuracy 0.81; the miss d037 is answered via the "how much" vs "revenue" cue precedence, recorded in T10.md; reports/results/generation_dev.md. Dev fit, test in T11)
- [x] Verifier metrics (precision/recall on `eval/verifier_claims.jsonl`) are in reports/ (test split, one-time `--final-test` on freeze hash 6eea91199c83e21b: full verifier macro-F1 0.655 [95% CI 0.48, 0.82] in the primary full-chunk setting, 0.736 [0.56, 0.88] in the quote setting; per-label P/R/F1 for all systems in reports/results/verifier.csv and verifier.json; dev in reports/results/verifier_dev.md)
- [x] Verifier uses NLI/coverage, not just an LLM self-check (numeric check + NLI on unit-normalised text + name/year grounding; coverage-based retry/abstain. Dev macro-F1, chunk setting: full verifier 0.758 vs LLM self-check 0.309 (1.5B) / 0.302 (0.5B); reports/results/verifier_dev.md)

## G. Optimisation (T11)
- [x] Tables/plots for: model size, chunk size, top-k, embedding model, flat vs HNSW, context length, latency — 2026-12-14, DEV only, `python -m nlpinv.eval.experiments summary`: reports/results/exp_summary_dev.md + reports/figures/{model_size,chunk_size,top_k,embedding,hnsw_ef_search,context_length,latency_stages}.png. 1.5B vs 0.5B abstention BA 0.806 vs 0.625 (GPU peak 4,976 vs 2,979 MB); chunk 128/256/512 routed R@8 0.688 each (text docs only); MiniLM vs bge-small routed R@8 0.667 vs 0.708; flat vs HNSW routed R@8 0.667 vs 0.625 (49.0 vs 28.6 ms); joint top-k x context: k3+4k and k8+4k tie at BA 0.847, k3+4k chosen (lower memory/latency); no OOM (4k peak 4,976 MB). Test runtime p50/p95 per stage in reports/report.md §4. data/index unchanged (reports/results/data_index_check.json, 32/32)
- [x] Final config.yaml values match the chosen config in the report — 2026-12-14: exp_summary_dev.json `config_matches_rule: true` (top_k 3, max_context_tokens 4096, 1.5B, 256 tokens, MiniLM-L6, flat); `tests/test_summary.py::test_config_matches_dev_summary` passes; frozen and tested on that config (final_freeze.json hash cb7a9935e1d477ed = eval_test.json state_hash)

## Evaluation (T11)
- [x] test.jsonl has ≥50 queries; spot-check 5 reference answers against the source docs yourself — ≥50 part checked 2026-12-14: 54 queries, 49 answerable (reports/results/eval_test.json). Spot-check 2026-12-14 (author's check): 5/5 correct (seed 11: t030, t031, t034, t037, t039; figures, units, years and entities match the source chunks, each answer addresses its question; P12 sentence for t034/t039 confirmed in P12#4); recorded in reports/spotcheck_test.md
- [x] Tuning used dev.jsonl only — 2026-12-14: every setting chosen from dev results (reports/results/eval_dev*.json, exp_*_dev.json, source eval/dev.jsonl); `run_eval.load_queries` reads test only from the `--final-test` path (tests/test_run_eval.py::test_test_split_refused_outside_final), which refuses unless the freeze hash matches and refuses a second run (test_final_test_guards); freeze written 01:46 (final_freeze.json) before the single test run (eval_test.json, same hash cb7a9935e1d477ed); verifier thresholds tuned on the dev split in T10
- [x] Retrieval metrics (Recall@k, MRR/nDCG) + answer metrics + baseline + ≥1 ablation + runtime reported — 2026-12-14, one-time `run_eval --final-test`, reports/results/eval_test.md/.json: full system Recall@3 0.449, Recall@8 0.622, MRR@10 0.389, nDCG@10 0.440; abstention BA 0.867 [0.80, 0.93] vs BM25-only RAG 0.796 and dense-only RAG 0.745; ablations no_router 0.816, no_multihop 0.857, no_verifier 0.759 (answers 2 of 5 unanswerable); 0.5B 0.735; token F1, gold-figure recall, citation precision with 95% CIs; latency p50/p95 per stage and GPU peak (4,864 MB). Write-up: reports/report.md §2-4
- [x] Failure analysis lists ≥5 real failures with causes — 2026-12-14, reports/failures.md: verifier test (c012, c057, c058 numeric; c059/c060 dehyphenation, cause verified on P10#123; c051, c056 high entailment; small test set; d037 cue precedence; empty inferences) and end-to-end test (t005 retrieval depth, t003 attribution grounding, t022 fact-sheet NLI, t026 coverage term, t044 stock vs flow, t034/t035 multi-hop), each with numbers from the results files

## UI & deliverables (T12)
- [x] Upload a new PDF in the app → it becomes searchable — 2026-12-14, author, sandbox (`python -m nlpinv.app_sandbox`): uploaded a new real PDF (IRENA Renewable energy highlights 2026), docs 35 → 36; "What was total renewable power capacity in 2025?" answered from IRENA#11 (5.2 TW, 49.5%), checked correct against the PDF; 2024 vs 2025 figures labelled period. Main data unchanged (launcher hash check)
- [x] Ask an unseen query; inspect evidence; switch/compare retrieval strategies side by side — 2026-12-14, author, "How much offshore wind capacity did Europe install in 2023?" (not in dev/test): evidence and citations inspected; Compare strategies shows BM25 / dense / graph / hybrid / adaptive side by side
- [x] README: install, build, run app, run eval — 2026-12-14, Claude's fresh-clone run followed the README: install, `check_sources --strict`, build, full pytest (308 passed at the time) and app server start OK; the app page was opened by the author via `python -m nlpinv.app_sandbox` on the main checkout. `python -m nlpinv.eval.run_eval` was **not** run in the fresh clone (it is documented; it was run in the main checkout for T11)
- [x] `docs/DATASET.md`: provenance, scope, limitations, licences
- [ ] Report: architecture, rationale, baselines, ablation, failures, recommendations
- [ ] `docs/AI_USAGE.md` complete; every number in report traceable to a results file
- [ ] You can explain each component in your own words (BM25 math, embeddings, NLI, RRF, LoRA/fine-tuning)
