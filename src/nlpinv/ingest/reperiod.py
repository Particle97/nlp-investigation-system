"""Recompute chunk.period in place: `python -m nlpinv.ingest.reperiod [--apply] [--examples 15 --seed 0]`.

Re-parses every stored source file with the current code and config, checks that chunk ids, texts and sections are
unchanged, and replaces only `period` (and the doc's params fingerprint, so `ingest.build` treats it as current).
Entities, relations, dedup flags and the dense/BM25 caches are keyed by chunk text, so nothing is re-embedded or
re-enriched. Default is a dry run: it reports the changes and writes nothing to the store.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path

from .build import _load_sources, ingest_setup, load_config
from .pipeline import make_chunks
from .parsers import parse
from .store import Store

log = logging.getLogger("nlpinv.ingest")
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def _sentences_with(text: str, period: str | None, n: int = 2, width: int = 220) -> list[str]:
    if not period:
        return []
    year = period[:4]
    out = [s.strip() for s in _SENT.split(text) if year in s]
    return [s if len(s) <= width else s[:width] + " ..." for s in out[:n]]


def recompute(cfg: dict, index_dir: str | None = None) -> tuple[Store, list[dict], dict]:
    """Returns (store, changes, stats). Raises if a re-parse would change any chunk id, text or section."""
    index = Path(index_dir or cfg["paths"]["index"])
    raw = Path(cfg["paths"]["raw"])
    su = ingest_setup(cfg)
    sources = _load_sources(Path(cfg["paths"]["sources"]))
    store = Store(index / "store.jsonl")
    changes, stats = [], Counter()
    for fname, e in sorted(store.entries.items()):
        src = sources.get(fname, {})
        parsed = parse(raw / fname, doc_id=src.get("doc_id"), pub_date=src.get("pub_date"))
        new = make_chunks(parsed, su["size"], su["overlap"], su["count"], su["period_rules"])
        old_plain = make_chunks(parsed, su["size"], su["overlap"], su["count"], None)
        stored = e["chunks"]
        if [(c.chunk_id, c.text, c.section) for c, _ in new] != [(c["chunk_id"], c["text"], c["section"]) for c in stored]:
            raise RuntimeError(f"{fname}: re-parse changes chunk ids/texts/sections; run ingest.build instead")
        for (c, _), (c0, _), rec in zip(new, old_plain, stored):
            stats["chunks"] += 1
            stats["old_code_matches_store"] += c0.period == rec["period"]  # sanity: the stored periods came from the old rule
            if c.period != rec["period"]:
                changes.append({"chunk_id": c.chunk_id, "fmt": e["doc"]["fmt"], "old": rec["period"], "new": c.period,
                                "old_sentences": _sentences_with(c.text, rec["period"]),
                                "new_sentences": _sentences_with(c.text, c.period)})
        e["_new_params"] = su["params"]
        e["_new_periods"] = [c.period for c, _ in new]
    stats["changed"] = len(changes)
    return store, changes, dict(stats)


def apply(store: Store) -> None:
    for e in store.entries.values():
        for rec, per in zip(e["chunks"], e.pop("_new_periods")):
            rec["period"] = per
        e["doc"]["params"] = e.pop("_new_params")
    store.save()


def summarise(changes: list[dict], stats: dict, k: int, seed: int) -> dict:
    trans = Counter(f"{c['old']} -> {c['new']}" for c in changes)
    kinds = Counter("year -> null" if c["new"] is None else "year -> other year" for c in changes)
    rng = random.Random(seed)
    sample = rng.sample(changes, min(k, len(changes)))
    return {"stats": stats, "by_fmt": dict(Counter(c["fmt"] for c in changes)), "kinds": dict(kinds),
            "old_counts": dict(Counter(c["old"] for c in changes).most_common()),
            "new_counts": dict(Counter(str(c["new"]) for c in changes).most_common()),
            "transitions": dict(trans.most_common()), "sample_seed": seed, "sample": sample}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--apply", action="store_true", help="write the new periods to the store (default: dry run)")
    ap.add_argument("--examples", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write the summary (all changes included) as JSON here")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(a.config)
    store, changes, stats = recompute(cfg)
    summary = summarise(changes, stats, a.examples, a.seed)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({**summary, "all_changes": changes}, indent=1, ensure_ascii=False),
                               encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "sample"}, indent=1))
    for c in summary["sample"]:
        print(f"\n{c['chunk_id']} ({c['fmt']}): {c['old']} -> {c['new']}")
        for s in c["old_sentences"]:
            print(f"   old: {s}")
        for s in c["new_sentences"]:
            print(f"   new: {s}")
    if a.apply:
        apply(store)
        log.info("store updated: %d chunk periods changed", len(changes))
    else:
        log.info("dry run: store not written")


if __name__ == "__main__":
    main()
