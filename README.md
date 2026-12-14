# Intelligent Multi-Document Investigation System

Investigates a corpus of renewable-energy and grid-transition documents. It answers questions with cited evidence and separates supported facts, conflicts, inferences, missing information and uncertainty.

## Submission contents
| What | Where |
|---|---|
| Source code and app | `src/nlpinv/` (pipeline modules), `app.py` (Streamlit UI; run it with `python -m nlpinv.app_sandbox`, see "Run the app (demo)"), `tests/` (pytest), `config.yaml` (all tunables) |
| Dataset and access instructions | `data/raw/` (25 committed files), `data/sources.csv` (provenance and licence of all 35), `docs/DATASET.md` (scope, licences, how to fetch the 10 restrictive-licence files with `scripts/fetch_sources.py`) |
| Technical report | `reports/report.md` (architecture with `reports/figures/architecture.png`, design rationale, results, failures, recommendations) |
| Evaluation results and failure analysis | `reports/results/` (every reported number; test run once: `eval_test.md`/`.json`), `reports/failures.md`, `eval/` (dev/test queries, verifier claims) |
| AI usage declaration | `docs/AI_USAGE.md` |
| Fine-tuned intent model | not in git (133.5 MB); GitHub release [`v1.0-submission`](https://github.com/Particle97/nlp-investigation-system/releases/tag/v1.0-submission), asset [`intent_model.zip`](https://github.com/Particle97/nlp-investigation-system/releases/download/v1.0-submission/intent_model.zip). See "Fine-tuned intent model" below |
| Manual verification | `docs/VERIFY.md`, `docs/APP_CHECKLIST.md` |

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
### Fine-tuned intent model (`models/intent`)
`run_eval` and the app use the T07 fine-tuned intent classifier in `models/intent`. Without it, multi-hop detection falls back to rule cues, and dev/test numbers will not match the report.

The exact fine-tuned model used for the reported results is included in the submission as `models/intent`. It can also be downloaded from the GitHub release `v1.0-submission`: [intent_model.zip](https://github.com/Particle97/nlp-investigation-system/releases/download/v1.0-submission/intent_model.zip) (123,299,179 bytes, SHA-256 `c9446872062d48e31602d967b64356cf774c5d5debcf67e9fe673d0361555c10`). Unzip it in the repository root; it extracts to `models/intent/`:
```powershell
Invoke-WebRequest https://github.com/Particle97/nlp-investigation-system/releases/download/v1.0-submission/intent_model.zip -OutFile intent_model.zip
(Get-FileHash intent_model.zip -Algorithm SHA256).Hash   # C9446872…555C10
Expand-Archive intent_model.zip -DestinationPath .
```
 It is not in git: `model.safetensors` is 133.5 MB (133,470,996 bytes), over GitHub's 100 MB file limit, and `models/` is gitignored. Copy the folder into the repository root. The files are `config.json`, `intent_meta.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json`, 134.2 MB in total. The SHA-256 of `model.safetensors` is `2fb0f996d3892cac7f9796af80e019eac6da73e2a98d6249ccaca9b2596a914a`. `intent_meta.json` records what it is: full fine-tuning of `sentence-transformers/all-MiniLM-L12-v2`, lr 5e-5, seed 0.

Retraining with `python -m nlpinv.nlu.experiments` reproduces it up to seed variation. The command runs the whole T07 selection: TF-IDF+LR, full fine-tuning of both candidate bases × 2 learning rates × 3 seeds, then LoRA × 2 learning rates × 3 seeds. That is 18 fine-tuning runs, about 6 min of GPU training on an RTX 4050 (sum of `train_seconds` in `reports/results/intent.json`), plus base-model downloads and scoring. It saves to `models/intent` the best-validation seed of the config with the best mean validation macro-F1. Validation is on the train/validation split of `data/train/intent.jsonl` only. GPU training is not bit-exact, so the weights, and possibly the chosen seed, can differ slightly. **It also overwrites `reports/results/intent.{csv,json,md}`**, so run it on a copy, or restore those files with `git checkout -- reports/results/intent.*`, if you only want the model.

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
