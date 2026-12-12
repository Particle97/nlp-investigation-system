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
streamlit run app.py                 # UI
python -m nlpinv.eval.run_eval       # metrics -> reports/results
pytest
```

## Docs
- `docs/DATASET.md`: dataset provenance, scope, limitations
- `reports/report.md`: technical report
- `docs/AI_USAGE.md`: AI usage declaration
- `docs/VERIFY.md`: manual verification checklist
