# CLAUDE.md

NLP exam project: **Intelligent Multi-Document Investigation System** (Python).
Deadline: **Mon 2026-12-14, 19:00**. Domain: **Sustainability — renewable energy & grid transition**.
Work is tracked as GitHub issues T01–T12 = #1–#12 (`gh issue view <n>`). Waves: 1 = T01 T02 T03, 2 = T04 T05 T07, 3 = T06 T08 T09 T10, 4 = T11 T12. Specs: `docs/tickets/TNN.md` (mirror of the issue; read the file, not the issue, to save tokens). If you change scope, edit both. This file has the rules.

## Hard rules (graded by the exam)
- Never fabricate results, numbers, or citations. Every metric in `reports/` must come from a script in this repo, run on real data.
- `eval/test.jsonl` (≥50 queries) is **test-only**. Never tune, train, or pick thresholds on it. Use `eval/dev.jsonl` for tuning.
- Training data for fine-tuning (`data/train/`) must not overlap with eval queries.
- Every answer claim carries a source reference: `doc_id` + `chunk_id`.
- Answers have 5 separate sections: supported facts, conflicting evidence, inferences, missing information, uncertainty.
- Self-verification must be more than "ask the LLM if it's right" (use NLI and coverage checks).
- `src/nlpinv/retrieval/bm25.py` is written from scratch (numpy/stdlib only). No `rank_bm25`.
- After significant AI-generated work, add a line to `docs/AI_USAGE.md` (what, prompt gist, how verified). This is a required deliverable.

## Stack (keep light: RTX 4050 6 GB, Windows, Python 3.13)
- Parsing: `pypdf`, `beautifulsoup4`, `pandas`. NER: spaCy `en_core_web_sm` or an HF NER model.
- Embeddings: `sentence-transformers` (default `all-MiniLM-L6-v2`). Index: `faiss-cpu` (Flat = exact, HNSW = approximate).
- NLI: `cross-encoder/nli-deberta-v3-small`. Fine-tuning: HF `transformers` (small encoder, e.g. MiniLM or DistilBERT).
- LLM: small local instruct model via `transformers` (default `Qwen/Qwen2.5-1.5B-Instruct`, compared with 0.5B). Configured in `config.yaml`.
- UI: Streamlit (`app.py`).
- All tunables (chunk size, k, model names, index type) live in `config.yaml`. Don't hardcode them.

## Layout
```
src/nlpinv/
  schema.py        shared dataclasses (Document, Chunk, Hit, Claim, Answer) — the contract between modules
  ingest/          parsers, cleaning, chunking, store (incremental)      T03
  enrich/          classify, dedup, ner, relations                       T04
  retrieval/       bm25 (scratch), dense, graph/temporal, router, fusion T05 T06
  nlu/             intent (fine-tuned), nli                              T07
  reasoning/       multihop, contradictions, generate, verify            T08 T09 T10
  eval/            metrics, run_eval, experiments                        T11
app.py             Streamlit UI                                          T12
data/raw/          source docs (committed if licence allows)   data/sources.csv = provenance log
data/index/        built artifacts (gitignored)
eval/              dev.jsonl, test.jsonl, verifier_claims.jsonl
reports/           results/*.csv|json, figures, report.md
docs/              DATASET.md, AI_USAGE.md, VERIFY.md, tickets/T01–T12.md
```

## Conventions
- Run as module: `python -m nlpinv.<pkg>.<mod>`; `pip install -e .` once.
- Each module has a small `tests/test_<module>.py` (pytest) on toy data; tests must run on CPU in seconds.
- Keep functions pure where possible; model loading cached in one place per model.
- Small commits per ticket; branch `t<NN>-<slug>`; PR body says `Closes #<n>`.
- When a ticket is done, tick its rows in `docs/VERIFY.md` only after running the check, not before.
