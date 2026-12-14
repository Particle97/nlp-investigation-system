"""Chunk counts of the store vs the retrieval indexes (T12 report reconciliation).

    python -m nlpinv.ingest.counts            # -> reports/results/chunk_counts.json

- stored: every chunk in store.jsonl (what `ingest.build` logs as "N chunks"), including docs flagged `duplicate_of`.
- indexed: the chunks the retrievers see (`retrieval.base.Corpus`: docs with `duplicate_of` excluded; near-duplicate
  excerpts kept). Cross-checked against the ids in the dense index (dense/meta.json).
Text = pdf/html/txt chunks; rows = csv/json row chunks.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .build import load_config
from .store import Store

TEXT_FMTS = ("pdf", "html", "txt")


def chunk_counts(cfg: dict) -> dict:
    index = Path(cfg["paths"]["index"])
    store = Store(index / "store.jsonl")
    stored, indexed = Counter(), Counter()
    duplicates, near = {}, {}
    for e in store.entries.values():
        d = e["doc"]
        kind = "text" if d["fmt"] in TEXT_FMTS else "rows"
        n = len(e["chunks"])
        stored[kind] += n
        if d.get("duplicate_of"):
            duplicates[d["doc_id"]] = {"duplicate_of": d["duplicate_of"], "fmt": d["fmt"], "chunks": n}
        else:
            indexed[kind] += n
        if (d.get("meta") or {}).get("near_duplicate_of"):
            near[d["doc_id"]] = {"near_duplicate_of": d["meta"]["near_duplicate_of"], "chunks": n}
    out = {"store": str(index / "store.jsonl"), "docs": len(store.entries),
           "stored": {**dict(stored), "total": sum(stored.values())},
           "indexed": {**dict(indexed), "total": sum(indexed.values())},
           "excluded_duplicate_docs": duplicates,
           "near_duplicate_docs_kept": near}
    meta = index / "dense" / "meta.json"
    if meta.exists():
        out["dense_index_ids"] = len(json.loads(meta.read_text(encoding="utf-8"))["ids"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Count stored vs indexed chunks")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="reports/results/chunk_counts.json")
    a = ap.parse_args(argv)
    res = chunk_counts(load_config(a.config))
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
