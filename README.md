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
streamlit run app.py                 # UI on the main data (config.yaml)
python -m nlpinv.eval.run_eval       # metrics -> reports/results
pytest
```

## App with uploads (keep the reported data untouched)
Uploading in the app adds files to the configured `paths.raw` and updates the index in place. To try uploads, run the app on a copy of the data:
```powershell
python -m nlpinv.app_support sandbox data/app_sandbox                 # copies data/raw, data/index, data/sources.csv
streamlit run app.py -- --config data/app_sandbox/config.yaml         # sidebar shows the data folders in use
python -m nlpinv.app_support hash before.json                         # optional: hash the main data before / after
python -m nlpinv.app_support compare before.json after.json           #   "unchanged": true
```
Tabs: **Answer** (5 sections, citations open the chunk text with NER highlights), **Trace** (intent, multi-hop, verifier NLI scores, contradiction stats, entities, timings), **Compare strategies** (BM25 / dense / graph / hybrid / adaptive side by side), **Contradiction check** (T09 on chosen chunks or two named claims), **Documents**. A guided run of the open VERIFY items is in `docs/APP_CHECKLIST.md`.

## Docs
- `docs/DATASET.md`: dataset provenance, scope, limitations
- `reports/report.md`: technical report
- `docs/AI_USAGE.md`: AI usage declaration
- `docs/VERIFY.md`: manual verification checklist
- `docs/APP_CHECKLIST.md`: app runs for the open VERIFY items (§0, §UI, §C, §E)
