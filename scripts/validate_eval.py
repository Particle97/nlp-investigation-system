"""T02 check. Validates eval/test.jsonl, eval/dev.jsonl, eval/verifier_claims.jsonl.

Evidence strings (queries: `evidence`; claims: `evidence_chunk_ids`) take one of two forms:
  "P02 :: exact verbatim quote from that doc"   -> quote is checked against data/raw/<file>
  "P02#12"                                      -> chunk reference (usable once T03 exists; not text-checked)

Default (fresh clone): docs whose licence starts with 'Restrictive' may be absent from data/raw
(gitignored); quotes citing them are skipped with a WARNING.
--strict (after scripts/fetch_sources.py): all source files must be present and every quote must match.
--no-quotes: skip the (slow) verbatim quote check; formats, doc_ids, splits and counts are still checked.
A quote that does not match a present document is always an ERROR.
"""
import csv, difflib, json, re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sources import check as check_sources  # noqa: E402

QTYPES = ["exact", "semantic", "temporal", "relational", "multihop", "conflict", "missing"]
TEST_TARGET = {"exact": 8, "semantic": 8, "temporal": 8, "relational": 6, "multihop": 10, "conflict": 6, "missing": 5}
LABELS = ["supported", "unsupported", "contradicted"]
SPLITS = ["dev", "test"]
MIN_PER_SPLIT_LABEL = 5
MIN_TEST, DEV_RANGE, MIN_CLAIMS, MIN_PER_LABEL = 50, (10, 60), 50, 10  # dev widened for T10 (abstention + verifier tuning)
MIN_QUOTE_CHARS = 20
NEAR_DUP = 0.90
QUOTE_RE = re.compile(r"^(?P<doc>[A-Za-z]\d+)\s*::\s*(?P<quote>.+)$", re.S)
CHUNK_RE = re.compile(r"^(?P<doc>[A-Za-z]\d+)#(?P<chunk>\d+)$")

_text_cache = {}


def norm(s, keep_hyphen=False):
    """Line-break hyphens are ambiguous ('year-\non-year' vs 'infra-\nstructure'), so documents are
    normalised both ways (hyphen dropped / kept) and a quote may match either."""
    s = unicodedata.normalize("NFKC", s).replace("­", "")
    s = re.sub(r"(\w)-\s*\n\s*(\w)", (r"\1-\2" if keep_hyphen else r"\1\2"), s)
    s = s.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                   "–": "-", "—": "-", "−": "-"}))
    return re.sub(r"\s+", " ", s).strip().casefold()


def doc_text(path: Path):
    """(joined, hyphen-kept) normalised plain text of a raw document (pdf/html/csv)."""
    if path in _text_cache:
        return _text_cache[path]
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        raw = "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    elif ext in (".html", ".htm"):
        from bs4 import BeautifulSoup
        raw = BeautifulSoup(path.read_bytes(), "html.parser").get_text(" ")
    else:
        raw = path.read_text(encoding="utf-8", errors="replace")
    _text_cache[path] = (norm(raw), norm(raw, keep_hyphen=True))
    return _text_cache[path]


def load_jsonl(path: Path, errs):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            errs.append(f"{path.name}:{i} invalid JSON ({e.msg})")
            continue
        if not isinstance(obj, dict):
            errs.append(f"{path.name}:{i} not a JSON object")
            continue
        obj["_line"] = i
        rows.append(obj)
    return rows


def check_evidence(ev, where, sources, root, strict, errs, warns, quotes=True):
    """Validate a list of evidence strings; return the set of doc_ids cited."""
    docs = set()
    if not isinstance(ev, list) or not all(isinstance(e, str) for e in ev):
        errs.append(f"{where}: evidence must be a list of strings")
        return docs
    for e in ev:
        m = QUOTE_RE.match(e.strip()) or CHUNK_RE.match(e.strip())
        if not m:
            errs.append(f"{where}: bad evidence format {e[:60]!r} (use 'DOC :: quote' or 'DOC#chunk')")
            continue
        doc = m.group("doc")
        docs.add(doc)
        if doc not in sources:
            errs.append(f"{where}: unknown doc_id {doc}")
            continue
        if "quote" not in m.groupdict() or not quotes:
            continue
        quote = norm(m.group("quote"))
        if len(quote) < MIN_QUOTE_CHARS:
            errs.append(f"{where}: quote too short (<{MIN_QUOTE_CHARS} chars): {m.group('quote')[:40]!r}")
            continue
        row = sources[doc]
        path = root / "data" / "raw" / row["filename"]
        if not path.exists():
            msg = f"{where}: {doc} file absent, quote not checked"
            if strict:
                errs.append(msg)
            elif row["licence"].startswith("Restrictive"):
                warns.append(msg)
            else:
                errs.append(f"{where}: {doc} file missing from data/raw (run scripts/fetch_sources.py)")
            continue
        if not any(quote in t for t in doc_text(path)):
            errs.append(f"{where}: quote not found verbatim in {doc}: {m.group('quote')[:70]!r}")
    return docs


def check_queries(rows, name, sources, root, strict, errs, warns, quotes=True):
    for r in rows:
        w = f"{name}:{r['_line']}"
        for k, t in [("id", str), ("type", str), ("question", str), ("answer", str),
                     ("evidence", list), ("answerable", bool)]:
            if not isinstance(r.get(k), t):
                errs.append(f"{w}: field '{k}' missing or not {t.__name__}")
        if errs and any(e.startswith(w) for e in errs):
            continue
        if r["type"] not in QTYPES:
            errs.append(f"{w}: type {r['type']!r} not in {QTYPES}")
        if not r["question"].strip() or not r["answer"].strip():
            errs.append(f"{w}: empty question/answer")
        docs = check_evidence(r["evidence"], w, sources, root, strict, errs, warns, quotes)
        if r["answerable"] and not r["evidence"]:
            errs.append(f"{w}: answerable query needs evidence")
        if not r["answerable"] and r["evidence"]:
            errs.append(f"{w}: unanswerable query must have empty evidence")
        if r["type"] == "missing" and r["answerable"]:
            errs.append(f"{w}: type 'missing' must have answerable=false")
        if r["type"] != "missing" and not r["answerable"]:
            errs.append(f"{w}: only type 'missing' may be unanswerable")
        if r["type"] in ("multihop", "conflict") and r["answerable"] and len(docs) < 2:
            errs.append(f"{w}: {r['type']} query must cite >=2 distinct docs")


def check_dupes(items, errs, label):
    """items: list of (where, text). Flags exact and near duplicates."""
    normed = [(w, norm(t)) for w, t in items]
    for i, (w1, a) in enumerate(normed):
        for w2, b in normed[i + 1:]:
            if a == b:
                errs.append(f"{label}: duplicate {w1} == {w2}")
            elif difflib.SequenceMatcher(None, a, b).ratio() >= NEAR_DUP:
                errs.append(f"{label}: near-duplicate {w1} ~ {w2}")


def validate(root=ROOT, strict=False, quotes=True):
    """quotes=False skips the (slow, PDF-parsing) verbatim quote check; formats and doc_ids are still checked."""
    root = Path(root)
    errs, warns = [], []
    srows, _, serrs = check_sources(root, strict=strict)
    errs += [f"sources: {e}" for e in serrs]
    sources = {r["doc_id"]: r for r in srows}
    ev = root / "eval"
    files = {n: ev / f"{n}.jsonl" for n in ("test", "dev", "verifier_claims")}
    for n, p in files.items():
        if not p.exists():
            errs.append(f"missing {p.name}")
    if errs and any(e.startswith("missing ") for e in errs):
        return errs, warns, {}
    test, dev = (load_jsonl(files[n], errs) for n in ("test", "dev"))
    claims = load_jsonl(files["verifier_claims"], errs)
    check_queries(test, "test.jsonl", sources, root, strict, errs, warns, quotes)
    check_queries(dev, "dev.jsonl", sources, root, strict, errs, warns, quotes)

    # counts / mix
    if len(test) < MIN_TEST:
        errs.append(f"test.jsonl has {len(test)} queries, need >={MIN_TEST}")
    if not DEV_RANGE[0] <= len(dev) <= DEV_RANGE[1]:
        errs.append(f"dev.jsonl has {len(dev)} queries, expected {DEV_RANGE[0]}-{DEV_RANGE[1]}")
    counts = {t: sum(1 for r in test if r.get("type") == t) for t in QTYPES}
    for t, n in TEST_TARGET.items():
        if counts[t] == 0:
            errs.append(f"test.jsonl has no '{t}' queries")
        elif counts[t] < n:
            warns.append(f"test.jsonl '{t}': {counts[t]} (target {n})")

    # ids, duplicates, test/dev overlap (any dev question too close to a test question is leakage)
    ids = [r.get("id") for r in test + dev]
    for i in {x for x in ids if ids.count(x) > 1}:
        errs.append(f"duplicate id {i}")
    check_dupes([(f"test:{r['_line']}", r["question"]) for r in test if isinstance(r.get("question"), str)], errs, "test")
    check_dupes([(f"dev:{r['_line']}", r["question"]) for r in dev if isinstance(r.get("question"), str)], errs, "dev")
    tq = [(f"test:{r['_line']}", norm(r["question"])) for r in test if isinstance(r.get("question"), str)]
    for r in dev:
        if not isinstance(r.get("question"), str):
            continue
        d = norm(r["question"])
        for w, t in tq:
            if d == t or difflib.SequenceMatcher(None, d, t).ratio() >= NEAR_DUP:
                errs.append(f"test/dev overlap: dev:{r['_line']} ~ {w}")

    # verifier claims
    for c in claims:
        w = f"verifier_claims.jsonl:{c['_line']}"
        if not isinstance(c.get("claim"), str) or not c["claim"].strip():
            errs.append(f"{w}: claim missing/empty")
            continue
        if c.get("label") not in LABELS:
            errs.append(f"{w}: label {c.get('label')!r} not in {LABELS}")
        if c.get("split") not in SPLITS:
            errs.append(f"{w}: split {c.get('split')!r} not in {SPLITS}")
        if not c.get("evidence_chunk_ids"):
            errs.append(f"{w}: needs at least one evidence item")
        else:
            c["_docs"] = check_evidence(c["evidence_chunk_ids"], w, sources, root, strict, errs, warns, quotes)
    if len(claims) < MIN_CLAIMS:
        errs.append(f"verifier_claims.jsonl has {len(claims)} claims, need >={MIN_CLAIMS}")
    lab = {l: sum(1 for c in claims if c.get("label") == l) for l in LABELS}
    for l, n in lab.items():
        if n < MIN_PER_LABEL:
            errs.append(f"verifier_claims.jsonl: only {n} '{l}' claims, need >={MIN_PER_LABEL}")
    # Duplicates: identical text anywhere is an error; near-duplicates only within one label
    # (minimal pairs with different labels, e.g. '12 turbines' vs '20 turbines', are intentional).
    cl = [c for c in claims if isinstance(c.get("claim"), str)]
    seen = {}
    for c in cl:
        k = norm(c["claim"])
        if k in seen:
            errs.append(f"claims: duplicate claim text at lines {seen[k]} and {c['_line']}")
        seen.setdefault(k, c["_line"])
    for l in LABELS:
        check_dupes([(f"claims:{c['_line']}", c["claim"]) for c in cl if c.get("label") == l], errs, f"claims[{l}]")

    # dev/test split of claims (T10 tunes on 'dev', reports on 'test'): enough of each label per split,
    # and no source document cited by claims in both splits (otherwise tuning leaks into the report).
    by_split = {s: [c for c in claims if c.get("split") == s] for s in SPLITS}
    for s, cs in by_split.items():
        for l in LABELS:
            n = sum(1 for c in cs if c.get("label") == l)
            if n < MIN_PER_SPLIT_LABEL:
                errs.append(f"verifier_claims.jsonl: split '{s}' has only {n} '{l}' claims, need >={MIN_PER_SPLIT_LABEL}")
    docs = {s: set().union(*(c.get("_docs", set()) for c in cs)) if cs else set() for s, cs in by_split.items()}
    for d in sorted(docs["dev"] & docs["test"]):
        errs.append(f"verifier_claims.jsonl: doc {d} is cited by claims in both 'dev' and 'test' splits")

    stats = {"test": len(test), "dev": len(dev), "claims": len(claims), "test_by_type": counts, "claims_by_label": lab,
             "claims_by_split": {s: len(cs) for s, cs in by_split.items()}}
    return errs, warns, stats


if __name__ == "__main__":
    strict = "--strict" in sys.argv
    errs, warns, stats = validate(strict=strict, quotes="--no-quotes" not in sys.argv)
    print(("STRICT " if strict else "") + "stats:", json.dumps(stats))
    for w in warns:
        print("WARN ", w)
    for e in errs:
        print("ERROR", e)
    sys.exit(1 if errs else 0)
