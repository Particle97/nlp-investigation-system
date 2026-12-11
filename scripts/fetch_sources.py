"""Download manifest entries into data/raw/.

Usage: python scripts/fetch_sources.py [doc_id ...]
  no ids : fetch only files that are missing (safe to re-run)
  ids    : re-download those files

Prints one line per file. Exit code 1 if any download failed.
sha256 in manifest.csv is the hash seen on 2026-12-11. A mismatch is reported as
CHANGED (upstream content drifted, e.g. live web pages or 'latest' data files); the file is
still saved. Known quirks: see docs/DATASET.md "Reproducing the dataset".
"""
import csv, hashlib, sys, time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = "nlp-exam-corpus-fetcher/1.0 (student coursework)"

def fetch_one(r):
    resp = requests.get(r["url"], headers={"User-Agent": UA}, timeout=90, allow_redirects=True)
    if resp.status_code != 200:
        return f'FAIL http {resp.status_code}'
    body = resp.content
    if r["filename"].endswith(".pdf") and not body.startswith(b"%PDF"):
        return "FAIL not a PDF (blocked or error page)"
    (RAW / r["filename"]).write_bytes(body)
    h = hashlib.sha256(body).hexdigest()
    return "ok" if h == r["sha256"] else "ok-CHANGED (hash differs from manifest)"

def main(ids):
    RAW.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / "scripts" / "manifest.csv", encoding="utf-8")))
    failed = 0
    for r in rows:
        if ids and r["doc_id"] not in ids:
            continue
        if not ids and (RAW / r["filename"]).exists():
            continue
        try:
            status = fetch_one(r)
        except Exception as e:
            status = f"FAIL {type(e).__name__}"
        failed += status.startswith("FAIL")
        print(f'{r["doc_id"]}\t{status}\t{r["filename"]}')
        time.sleep(1)
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main(set(sys.argv[1:]))
