"""Incremental ingestion: `python -m nlpinv.ingest.build [--force]`.

Only new/changed files (by sha256 or chunking params) are re-parsed; removed files are dropped; the rest is untouched.
Index updaters (hook for T05) are called with the chunk ids that were added and removed.
"""
from __future__ import annotations

import argparse
import csv
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import yaml

from .chunking import WORD_TOKEN_RATIO, get_counter
from .parsers import SUPPORTED, parse
from .pipeline import make_chunks
from .store import Store, params_fingerprint, sha256_file

PARSER_VERSION = 8  # bump when parsing/cleaning/chunking logic changes, so stale store entries are rebuilt
log = logging.getLogger("nlpinv.ingest")
IndexUpdater = Callable[[list[str], list[str]], None]  # (added_chunk_ids, removed_chunk_ids)
_updaters: list[IndexUpdater] = []


def register_index_updater(fn: IndexUpdater) -> None:
    """T05 registers its BM25/dense updaters here."""
    _updaters.append(fn)


def load_config(path: str | Path = "config.yaml") -> dict:
    """Read a config. A file with `extends: <base>` (path relative to the working directory) is deep-merged over the base,
    e.g. the T12 app sandbox config, which only overrides `paths`."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("extends", None)
    return _merge(load_config(base), cfg) if base else cfg


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load_sources(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["filename"]: r for r in csv.DictReader(f)}


def ingest_setup(cfg: dict) -> dict:
    """Token counter, chunk sizes, period rules and the params fingerprint stored with each doc (shared with reperiod)."""
    size, overlap = cfg["chunking"]["size_tokens"], cfg["chunking"]["overlap_tokens"]
    tok_name = cfg["models"]["embedding"]
    count = get_counter(tok_name)
    exact = count.__name__ != "approx_count"
    if cfg["chunking"].get("require_exact_tokenizer") and not exact:
        raise RuntimeError(
            f"chunking.require_exact_tokenizer is true but the tokenizer for {tok_name!r} is not cached, so chunk "
            "sizes would be estimated and chunk ids would change once it is. Cache it once with network access: "
            f"python -c \"from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('{tok_name}')\"")
    period_rules = (cfg.get("dates") or {}).get("period")
    return {"size": size, "overlap": overlap, "count": count, "period_rules": period_rules,
            "counter_used": tok_name if exact else "approx_word_x%.1f" % WORD_TOKEN_RATIO,  # recorded in each doc's meta
            "params": params_fingerprint(v=PARSER_VERSION, size=size, overlap=overlap, tok=tok_name, exact=exact,
                                         period=period_rules)}


def build(cfg: dict, force: bool = False, raw_dir: str | None = None, index_dir: str | None = None,
          enrich: bool = True, indexes: bool = False) -> dict:
    t0 = time.time()
    raw = Path(raw_dir or cfg["paths"]["raw"])
    index = Path(index_dir or cfg["paths"]["index"])
    su = ingest_setup(cfg)
    size, overlap, count, period_rules = su["size"], su["overlap"], su["count"], su["period_rules"]
    counter_used, params = su["counter_used"], su["params"]
    sources = _load_sources(Path(cfg["paths"]["sources"]))
    store = Store(index / "store.jsonl")

    files = sorted(p for p in raw.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    names = {p.name for p in files}
    stats = Counter()
    added: list[str] = []
    removed: list[str] = []

    for gone in sorted(set(store.entries) - names):
        removed += [c["chunk_id"] for c in store.entries[gone]["chunks"]]
        store.remove(gone)
        stats["removed"] += 1
        log.info("removed   %s", gone)

    for p in files:
        sha = sha256_file(p)
        if not force and store.is_current(p.name, sha, params):
            stats["skipped"] += 1
            continue
        t1 = time.time()
        src = sources.get(p.name, {})
        parsed = parse(p, doc_id=src.get("doc_id"), pub_date=src.get("pub_date"))
        for w in parsed.warnings:
            log.warning("%s: %s", p.name, w)
            stats["warnings"] += 1
        chunks = make_chunks(parsed, size, overlap, count, period_rules)
        parsed.doc.meta["chunk_counter"] = counter_used
        if p.name in store.entries:
            removed += [c["chunk_id"] for c in store.entries[p.name]["chunks"]]
            stats["changed"] += 1
            verb = "changed"
        else:
            stats["new"] += 1
            verb = "new"
        store.put(p.name, sha, params, parsed.doc, chunks)
        added += [c.chunk_id for c, _ in chunks]
        log.info("%-9s %s -> %d chunks (%.1fs)", verb, p.name, len(chunks), time.time() - t1)

    dirty = bool(stats["new"] or stats["changed"] or stats["removed"] or not store.path.exists())
    enrich_stats = {}
    if enrich and cfg.get("enrich", {}).get("enabled"):  # T04: dedup, doc_type, entities, relations (cached, incremental)
        from ..enrich.pipeline import enrich_store
        enrich_stats = enrich_store(store, cfg, sources, force=force)
        dirty |= enrich_stats["changed"]
    if dirty:
        store.save()
    if added or removed:
        for fn in _updaters:
            fn(added, removed)
    if indexes and cfg.get("retrieval", {}).get("build_indexes"):  # T05: BM25 / dense / graph, synced to the active chunks
        from ..retrieval.index import sync_indexes  # synced even when nothing was added: a duplicate flag may have changed
        sync_indexes(store, cfg, index)
    by_fmt = Counter(e["doc"]["fmt"] for e in store.entries.values())
    n_chunks = sum(len(e["chunks"]) for e in store.entries.values())
    log.info("done in %.1fs: %d new / %d changed / %d removed / %d skipped; %d docs, %d chunks; by fmt %s",
             time.time() - t0, stats["new"], stats["changed"], stats["removed"], stats["skipped"],
             len(store.entries), n_chunks, dict(by_fmt))
    return {**{k: stats[k] for k in ("new", "changed", "removed", "skipped", "warnings")}, "docs": len(store.entries), "chunks": n_chunks, "by_fmt": dict(by_fmt),
            "enrich": enrich_stats, "added_ids": added, "removed_ids": removed}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force", action="store_true", help="reprocess every file")
    ap.add_argument("--raw")
    ap.add_argument("--index")
    ap.add_argument("--no-enrich", action="store_true", help="skip the T04 enrichment stage")
    ap.add_argument("--no-index", action="store_true", help="skip syncing the T05 retrieval indexes")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build(load_config(a.config), force=a.force, raw_dir=a.raw, index_dir=a.index,
          enrich=not a.no_enrich, indexes=not a.no_index)


if __name__ == "__main__":
    main()
