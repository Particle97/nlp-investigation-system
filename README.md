# Intelligent Multi-Document Investigation System

Investigates a corpus of renewable-energy and grid-transition documents. It answers questions with cited evidence and separates supported facts, conflicts, inferences, missing information and uncertainty.

## Setup (Windows, Python 3.11+)
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu130   # CUDA build (tested: RTX 4050, driver CUDA 13.x); drop the index for CPU
pip install -e .                       # install torch FIRST: on Windows the default PyPI torch is CPU-only
python -m spacy download en_core_web_sm   # not a PyPI dependency; needed for T04 (parsing/relations)
python -c "import torch; print(torch.cuda.is_available())"   # expect True with the CUDA build
```

## Data setup
The corpus (35 docs, offshore wind + grid, UK/EU/US 2020-2024) is in `data/raw/`. 25 files are committed; 10 restrictive-licence files are gitignored and must be fetched. Details: `docs/DATASET.md`.
```powershell
python scripts/fetch_sources.py             # download the missing (gitignored) files
python scripts/check_sources.py --strict    # all 35 files present and logged in data/sources.csv
python -m pytest tests/test_sources.py      # also passes on a fresh clone before fetching
```

## Run
```powershell
python -m nlpinv.ingest.build        # build / update index from data/raw (also syncs the BM25 / dense / graph indexes)
python -m nlpinv.retrieval.index     # sync only the retrieval indexes from the store
python -m nlpinv.retrieval.compare   # flat vs hnsw on dev queries -> reports/results
python -m nlpinv.app_sandbox         # UI on a disposable copy of the data (see below)
python -m nlpinv.eval.run_eval       # metrics -> reports/results
pytest
```
`run_eval` and the app use the fine-tuned intent classifier in `models/intent` (gitignored, not in the repo): train it once with `python -m nlpinv.nlu.experiments`. Without it, multi-hop detection falls back to rule cues and dev/test numbers will not match the report.

## Run the app (demo)
Use this for demos and examiners. The app runs on a **disposable copy** of the data, so uploads never modify `data/raw` or `data/index`:
```powershell
python -m nlpinv.app_sandbox          # copy data -> data/app_sandbox, start the app on it, open http://localhost:8501
```
Stop it with Ctrl+C. The launcher then re-hashes `data/raw`, `data/index` and `data/sources.csv`, prints `"unchanged": true` and deletes `data/app_sandbox` (`--keep` keeps it, `--port` changes the port). The sidebar shows which data folders the app is using. `streamlit run app.py` without it runs on the main data, and an upload there changes the index.

Tabs: **Answer** (5 sections; citations open the chunk text with NER highlights), **Trace** (intent, multi-hop, verifier NLI scores, contradiction stats, entities, timings), **Compare strategies** (BM25 / dense / graph / hybrid / adaptive side by side), **Contradiction check** (T09 on chosen chunks or two named claims), **Documents**. A guided run of the open VERIFY items is in `docs/APP_CHECKLIST.md`.

Manual equivalent: `python -m nlpinv.app_support sandbox data/app_sandbox`, then `streamlit run app.py -- --config data/app_sandbox/config.yaml`, with `python -m nlpinv.app_support hash` / `compare` before and after.

## Reproducibility note
A fresh clone (new venv, README steps, `python -m nlpinv.ingest.build`) rebuilt a `store.jsonl` byte-identical to `data/index/store.jsonl`. Its `bm25.pkl` differs in bytes only: the same 109,380 chunk ids, doc lengths, avgdl and df for all 139,416 terms, and the same scores and top-10 on 10 queries. Only the slot order and term ids differ, because the main index was built incrementally (`scripts/compare_bm25.py`, `reports/results/bm25_fresh_vs_main.json`). Chunk counts: 109,735 stored, 109,380 indexed (the duplicate P16 is excluded; `python -m nlpinv.ingest.counts`).

## Docs
- `docs/DATASET.md`: dataset provenance, scope, limitations
- `reports/report.md`: technical report
- `docs/AI_USAGE.md`: AI usage declaration
- `docs/VERIFY.md`: manual verification checklist
- `docs/APP_CHECKLIST.md`: app runs for the open VERIFY items (§0, §UI, §C, §E)
