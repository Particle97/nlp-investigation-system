# Intelligent Multi-Document Investigation System

Investigates a corpus of renewable-energy and grid-transition documents. It answers questions with cited evidence and separates supported facts, conflicts, inferences, missing information and uncertainty.

## Setup (Windows, Python 3.11+)
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA build; drop the index for CPU
pip install -e .
python -m spacy download en_core_web_sm
```

## Run
```powershell
python -m nlpinv.ingest.build        # build / update index from data/raw
streamlit run app.py                 # UI
python -m nlpinv.eval.run_eval       # metrics -> reports/results
pytest
```

## Docs
- `docs/DATASET.md`: dataset provenance, scope, limitations
- `reports/report.md`: technical report
- `docs/AI_USAGE.md`: AI usage declaration
- `docs/VERIFY.md`: manual verification checklist
