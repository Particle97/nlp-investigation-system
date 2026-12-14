"""T12 helpers for app.py, kept free of Streamlit so they can be tested on toy data.

- config: `load_app_config` reads a config file; a file with `extends: <base>` is deep-merged over that base, so a
  sandbox config only overrides `paths` (every tunable still comes from config.yaml).
- sandbox: `make_sandbox` copies data/raw, data/index and data/sources.csv into a separate folder and writes a config
  pointing there, so uploads in the app never touch the data the reported results were computed on.
- hashing: `hash_data` / `compare_hashes` prove that the main data folders are unchanged after an app session.
- uploads: `save_upload` writes an uploaded file into the configured raw folder; `ingest` then runs the normal
  incremental build (T03 ingest + T04 enrichment + index sync), which only processes new or changed files.
- views: plain dicts/lists for the 5 answer sections, citations, verifier scores, entities and strategy comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import yaml

from .ingest.parsers import SUPPORTED


# ---- config -------------------------------------------------------------------------------------------------------
def load_app_config(path: str | Path = "config.yaml") -> dict:
    """Read a config; `extends: <file>` is loaded first and overridden (same loader as every CLI)."""
    from .ingest.build import load_config
    return load_config(path)


# ---- sandbox + hashing --------------------------------------------------------------------------------------------
def make_sandbox(cfg: dict, dest: str | Path, base_config: str = "config.yaml") -> Path:
    """Copy raw docs, index and sources.csv into `dest`; write dest/config.yaml (extends the base, overrides paths)."""
    dest = Path(dest)
    p = cfg["paths"]
    for key in ("raw", "index"):
        src = Path(p[key]).resolve()
        if dest.resolve() == src or src in dest.resolve().parents:
            raise SystemExit(f"sandbox {dest} must not be inside paths.{key} ({src})")
    if dest.exists():
        raise SystemExit(f"{dest} exists; remove it first or pick another folder")
    dest.mkdir(parents=True)
    shutil.copytree(p["raw"], dest / "raw")
    shutil.copytree(p["index"], dest / "index")
    shutil.copy2(p["sources"], dest / "sources.csv")
    conf = {"extends": base_config,
            "paths": {"raw": (dest / "raw").as_posix(), "index": (dest / "index").as_posix(),
                      "sources": (dest / "sources.csv").as_posix()}}
    (dest / "config.yaml").write_text("# app sandbox: a copy of the data folders; everything else from the base config\n"
                                      + yaml.safe_dump(conf, sort_keys=False), encoding="utf-8")
    return dest / "config.yaml"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hash_data(cfg: dict) -> dict:
    """sha256 of every file under paths.raw and paths.index, plus paths.sources; one digest over all of them."""
    p = cfg["paths"]
    files = {}
    for key in ("raw", "index"):
        root = Path(p[key])
        for f in sorted(root.rglob("*")):
            if f.is_file():
                files[f"{key}/{f.relative_to(root).as_posix()}"] = _sha(f)
    files["sources"] = _sha(Path(p["sources"]))
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"taken": time.strftime("%Y-%m-%d %H:%M:%S"), "paths": dict(p), "n_files": len(files), "digest": digest,
            "files": files}


def compare_hashes(before: dict, after: dict) -> dict:
    b, a = before["files"], after["files"]
    res = {"digest_before": before["digest"], "digest_after": after["digest"],
           "changed": sorted(k for k in b if k in a and a[k] != b[k]),
           "missing": sorted(k for k in b if k not in a), "added": sorted(k for k in a if k not in b)}
    res["unchanged"] = before["digest"] == after["digest"] and not (res["changed"] or res["missing"] or res["added"])
    return res


# ---- uploads ------------------------------------------------------------------------------------------------------
def save_upload(name: str, data: bytes, raw_dir: str | Path) -> tuple[Path, str]:
    """Write an uploaded file into raw_dir. Returns (path, status) with status new | unchanged.
    Refuses unsupported types and a different file under an existing name (never overwrites a source document)."""
    fname = Path(name).name
    if not re.fullmatch(r"[\w.\- ()]+", fname) or fname.startswith("."):
        raise ValueError(f"unsupported file name {fname!r}")
    if Path(fname).suffix.lower() not in SUPPORTED:
        raise ValueError(f"unsupported type {Path(fname).suffix!r}; allowed: {sorted(SUPPORTED)}")
    path = Path(raw_dir) / fname
    if path.exists():
        if path.read_bytes() == data:
            return path, "unchanged"
        raise ValueError(f"{fname} already exists with different content; rename the file to add it")
    path.write_bytes(data)
    return path, "new"


def ingest(cfg: dict, enrich: bool = True, indexes: bool = True) -> dict:
    """The normal incremental build on cfg's paths: ingest + T04 enrichment + BM25/dense/graph index sync (each still
    gated by its config switch inside build). Uploaded docs must be enriched (NER quantities/dates), or T09 cannot
    extract claims from them."""
    from .ingest.build import build
    return build(cfg, enrich=enrich, indexes=indexes)


# ---- views --------------------------------------------------------------------------------------------------------
SECTIONS = ("Supported facts", "Conflicting evidence", "Inferences", "Missing information", "Uncertainty")


def source_view(chunk_id: str, corpus) -> dict:
    """Everything shown when a citation is opened: the chunk text and its document metadata."""
    row = corpus.id2row.get(chunk_id)
    if row is None:
        return {"chunk_id": chunk_id, "missing": True, "text": "", "doc_id": chunk_id.split("#")[0]}
    raw = corpus.raw[row]
    doc = corpus.docs.get(raw["doc_id"], {})
    return {"chunk_id": chunk_id, "doc_id": raw["doc_id"], "title": doc.get("title", ""), "date": doc.get("date"),
            "fmt": doc.get("fmt"), "doc_type": doc.get("doc_type"), "section": raw.get("section", ""),
            "period": raw.get("period"), "text": raw["text"], "missing": False}


def _claim(c) -> dict:
    return {"text": c.text, "sources": list(c.sources), "confidence": round(float(c.confidence), 3), "status": c.status}


def conflict_view(items: list[dict]) -> list[dict]:
    """Answer.conflicting_evidence items (T09 to_items) as plain dicts."""
    return [{"kind": it.get("kind"), "reason": it.get("reason", ""), "values": it.get("values"), "nli": it.get("nli"),
             "note": it.get("note"), "claims": [_claim(c) for c in it["claims"]]} for it in items]


def answer_view(ans) -> dict:
    """The 5 sections, kept separate, each claim with its doc_id#chunk_id sources."""
    return {"question": ans.question, "abstained": ans.abstained,
            "Supported facts": [_claim(c) for c in ans.supported_facts],
            "Conflicting evidence": conflict_view(ans.conflicting_evidence),
            "Inferences": [_claim(c) for c in ans.inferences],
            "Missing information": list(ans.missing_information),
            "Uncertainty": ans.uncertainty}


def cited_ids(view: dict) -> list[str]:
    ids = [s for sec in ("Supported facts", "Inferences") for c in view[sec] for s in c["sources"]]
    ids += [s for it in view["Conflicting evidence"] for c in it["claims"] for s in c["sources"]]
    return list(dict.fromkeys(ids))


def verifier_rows(trace: dict) -> list[dict]:
    """Every generated claim with its verifier verdict and scores (T10), in the order generated."""
    rows = []
    for i, r in enumerate(trace.get("generation", {}).get("rounds", []), 1):
        for c in r.get("claims", []):
            row = {"round": i, "claim": c.get("text", ""), "label": c.get("label"), "sources": ", ".join(c.get("sources", []))}
            for k, v in c.items():
                if k not in ("text", "label", "sources", "cites", "invalid_cites") and isinstance(v, (int, float, str, bool)):
                    row[k] = round(v, 3) if isinstance(v, float) else v
            rows.append(row)
    return rows


def entity_segments(text: str, entities: list[dict]) -> list[tuple[str, str | None]]:
    """Split text into (segment, label-or-None) using entity char offsets; overlapping spans keep the first."""
    spans = sorted((e["start"], e["end"], e.get("label", "")) for e in entities
                   if isinstance(e.get("start"), int) and isinstance(e.get("end"), int) and 0 <= e["start"] < e["end"] <= len(text))
    out, pos = [], 0
    for s, e, lab in spans:
        if s < pos:
            continue
        if s > pos:
            out.append((text[pos:s], None))
        out.append((text[s:e], lab))
        pos = e
    if pos < len(text):
        out.append((text[pos:], None))
    return out


def claim_values(chunk_id: str, corpus, cfg: dict) -> list[str]:
    """The atomic claims (T09: one per QUANTITY/PERCENT entity) of a chunk, as their written values."""
    from .reasoning.normalize import claims_in_chunk, to_chunk
    ch = corpus.raw[corpus.id2row[chunk_id]]
    return [c.raw for c in claims_in_chunk(to_chunk(ch), corpus.docs.get(ch["doc_id"]), cfg)]


def pair_check(eng, corpus, spec_a: str, spec_b: str) -> dict:
    """Compare two named claims "chunk_id|value" (as eval.contradiction_demo --pair). Returns the T09 run dict."""
    from .reasoning.normalize import claims_in_chunk, to_chunk
    sides = []
    for spec in (spec_a, spec_b):
        cid, value = (x.strip() for x in spec.split("|", 1))
        if cid not in corpus.id2row:
            raise ValueError(f"{cid} is not in the index")
        ch = corpus.raw[corpus.id2row[cid]]
        cs = claims_in_chunk(to_chunk(ch), corpus.docs.get(ch["doc_id"]), eng.cfg)
        hit = next((c for c in cs if c.raw == value), None)
        if hit is None:
            raise ValueError(f"no claim {value!r} in {cid}; its claims: {[c.raw for c in cs]}")
        sides.append(hit)
    a, b = sides
    f = eng.finding(a, b, eng.nli_scores([(a, b)])[0])
    return {"findings": [f] if f else [], "n_claims": 2, "n_pairs": 1,
            "note": None if f else "the two claims are not comparable (no finding)", "uncertainty": []}


COMPARE = ("bm25", "dense", "graph", "hybrid", "routed")
COMPARE_LABELS = {"bm25": "BM25 (lexical)", "dense": "Dense (embeddings)", "graph": "Graph (entities/relations)",
                  "hybrid": "Hybrid RRF (no routing)", "routed": "Adaptive (router)"}


def compare_strategies(router, query: str, k: int, names=COMPARE) -> dict:
    """Top-k of each strategy for one query. Graph has no `strategy` of its own in Router.search, so it is queried
    directly (no filters). Also returns the router's plan for the query and how many strategies found each chunk."""
    trace: dict = {}
    out = {}
    for n in names:
        t = time.perf_counter()
        if n == "graph":
            g = router.retrievers.get("graph")
            hits = g.search(query, k) if g is not None else []
        else:
            hits = router.search(query, k=k, strategy=n, trace=trace)
        out[n] = {"ms": round(1000 * (time.perf_counter() - t), 1),
                  "hits": [{"rank": i, "chunk_id": h.chunk_id, "score": round(float(h.score), 4)} for i, h in enumerate(hits, 1)]}
    found: dict[str, int] = {}
    for v in out.values():
        for h in v["hits"]:
            found[h["chunk_id"]] = found.get(h["chunk_id"], 0) + 1
    plan = next((e for e in trace.get("retrieval", []) if e.get("strategy") == "routed"), {})
    return {"results": out, "found_by": found, "plan": {k_: plan.get(k_) for k_ in ("intent", "intent_source", "secondary",
                                                                                    "weights", "filters", "years")}}


# ---- CLI: sandbox + hash check ------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="T12 app helpers: data sandbox and data hash check")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sandbox", help="copy the data folders into DEST and write DEST/config.yaml")
    s.add_argument("dest")
    s.add_argument("--config", default="config.yaml")
    h = sub.add_parser("hash", help="hash paths.raw, paths.index, paths.sources of a config into OUT")
    h.add_argument("out")
    h.add_argument("--config", default="config.yaml")
    c = sub.add_parser("compare", help="compare two hash files")
    c.add_argument("before")
    c.add_argument("after")
    a = ap.parse_args(argv)
    if a.cmd == "sandbox":
        print(make_sandbox(load_app_config(a.config), a.dest, a.config))
    elif a.cmd == "hash":
        res = hash_data(load_app_config(a.config))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps({k: res[k] for k in ("taken", "paths", "n_files", "digest")}))
    else:
        res = compare_hashes(json.loads(Path(a.before).read_text(encoding="utf-8")),
                             json.loads(Path(a.after).read_text(encoding="utf-8")))
        print(json.dumps(res, indent=1))
        raise SystemExit(0 if res["unchanged"] else 1)


if __name__ == "__main__":
    main()
