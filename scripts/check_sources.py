"""T01 check. Every file in data/raw has a sources.csv row with licence + URL; 25-40 docs; >=3 formats.
Default (fresh clone): rows whose licence starts with 'Restrictive' may be absent (they are gitignored).
--strict (after scripts/fetch_sources.py): every row must have its file."""
import csv, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def check(root=ROOT, strict=False):
    rows = list(csv.DictReader(open(root / "data" / "sources.csv", encoding="utf-8")))
    raw = {p.name for p in (root / "data" / "raw").glob("*") if p.is_file() and not p.name.startswith(".")}
    logged = {r["filename"] for r in rows}
    local_only = {r["filename"] for r in rows if r["licence"].startswith("Restrictive")}
    errs = [f"no sources.csv row for {f}" for f in sorted(raw - logged)]
    missing = logged - raw if strict else (logged - raw) - local_only
    errs += [f"row without file {f}" for f in sorted(missing)]
    errs += [f"missing licence/url for {r['doc_id']}" for r in rows if not r["licence"].strip() or not r["url_or_source"].strip()]
    formats = {r["format"] for r in rows}
    return rows, formats, errs

if __name__ == "__main__":
    rows, formats, errs = check(strict="--strict" in sys.argv)
    print(len(rows), "docs; formats:", sorted(formats))
    for e in errs: print("ERROR", e)
    sys.exit(1 if errs or len(formats) < 3 or not 25 <= len(rows) <= 40 else 0)
