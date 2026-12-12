"""Enrichment stage run by `ingest.build` after parsing: dedup, doc_type, entities, relations. Incremental and cached.

Cache keys (so a build only redoes what changed):
  chunk entities + relations   sha256(chunk_id | sha256(chunk text) | ENRICH_VERSION | NER rules hash | relation rules hash)
                               stored in the chunk's meta["enrich"]; a re-parsed file gets fresh chunks without it
  doc_type                     sha256(text hashes of all docs | labels file | classifier config | embedding model | ENRICH_VERSION)
                               stored in the doc's meta["doc_type_key"] (LOO prediction depends on the other docs)
  dedup                        recomputed on every build (it is a property of the whole corpus), but from per-doc
                               MinHash/shingle signatures cached in <index>/enrich/ keyed by the doc's text hash

CSV/JSON row chunks get no stored entities: `ner.entities_of` derives them from chunk metadata at read time.
`ner_fn`, `rel_fn` and `classify_fn` can be injected (tests use fakes so no model is loaded).
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Callable

from . import dedup, ner, relations

ENRICH_VERSION = 1  # bump to force a full re-enrichment (e.g. after changing post-processing code outside the hashed rules)
log = logging.getLogger("nlpinv.enrich")
STEPS = ("dedup", "classify", "ner", "relations")


def _sha(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def chunk_key(chunk: dict, ner_hash: str, rel_hash: str) -> str:
    return _sha(chunk["chunk_id"], hashlib.sha256(chunk["text"].encode()).hexdigest(), ENRICH_VERSION, ner_hash, rel_hash)


def classify_key(entries: dict, cfg: dict) -> str:
    ec = cfg["enrich"]
    labels = Path(ec["doc_labels"]).read_bytes() if Path(ec["doc_labels"]).exists() else b""
    texts = sorted((e["doc"]["doc_id"], dedup.doc_text_hash(e["chunks"])) for e in entries.values())
    return _sha(texts, hashlib.sha256(labels).hexdigest(), sorted(ec["classify"].items(), key=str), ec["doc_types"],
                cfg["models"]["embedding"], ENRICH_VERSION)


def enrich_store(store, cfg: dict, sources: dict[str, dict], force: bool = False, steps=STEPS,
                 ner_fn: Callable | None = None, rel_fn: Callable | None = None, classify_fn: Callable | None = None) -> dict:
    """Mutates `store.entries` in place. Returns counts and `changed` (True if the store needs saving)."""
    t0 = time.time()
    ec = cfg["enrich"]
    stats = {"chunks_enriched": 0, "chunks_cached": 0, "docs_classified": 0, "dedup_changed": False, "changed": False}

    if "dedup" in steps:
        cache = Path(cfg["paths"]["index"]) / "enrich"
        stats["dedup_changed"] = dedup.apply_to_store(store, ec["dedup"], cache)
        stats["changed"] |= stats["dedup_changed"]

    if "classify" in steps:
        key = classify_key(store.entries, cfg)
        stale = {e["doc"]["doc_id"] for e in store.entries.values()
                 if force or (e["doc"].get("meta") or {}).get("doc_type_key") != key or not e["doc"].get("doc_type")}
        if stale:
            from .classify import classify_docs
            pred = (classify_fn or classify_docs)(store.entries, sources, cfg, only=stale)
            for e in store.entries.values():
                d = e["doc"]
                if d["doc_id"] in pred:
                    d["doc_type"] = pred[d["doc_id"]]
                    d.setdefault("meta", {})["doc_type_key"] = key
            stats["docs_classified"] = len(pred)
            stats["changed"] = True

    if "ner" in steps:
        nh, rh = ner.rules_hash(cfg), relations.rules_hash(cfg)
        todo = []  # (chunk dict, key)
        for e in store.entries.values():
            if e["doc"]["fmt"] in ("csv", "json"):
                continue
            for c in e["chunks"]:
                k = chunk_key(c, nh, rh)
                if not force and (c.get("meta") or {}).get("enrich") == k:
                    stats["chunks_cached"] += 1
                else:
                    todo.append((c, k))
        if todo:
            texts = [c["text"] for c, _ in todo]
            ents = (ner_fn or (lambda t: ner.extract(t, cfg)))(texts)
            rels = (rel_fn or (lambda t, en: relations.extract_batch(t, en, cfg)))(texts, ents) if "relations" in steps \
                else [[] for _ in texts]
            for (c, k), en, re_ in zip(todo, ents, rels):
                c["entities"], c["relations"] = en, re_
                c.setdefault("meta", {})["enrich"] = k
            stats["chunks_enriched"] = len(todo)
            stats["changed"] = True
    log.info("enrich: %d chunks enriched / %d cached, %d docs classified, dedup %s (%.1fs)", stats["chunks_enriched"],
             stats["chunks_cached"], stats["docs_classified"], "changed" if stats["dedup_changed"] else "unchanged",
             time.time() - t0)
    return stats
