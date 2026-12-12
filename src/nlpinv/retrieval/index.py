"""Build / load all T05 retrievers from the store and keep them in sync.

`python -m nlpinv.retrieval.index` syncs the indexes from `data/index/store.jsonl`; `ingest.build` calls `sync_indexes`
after every build that added/removed chunks or changed duplicate flags. Syncing is idempotent: the indexes are made to hold
exactly the active chunks (duplicates excluded), embedding or tokenising only what is new or edited.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Callable

from ..ingest.store import Store
from .base import Corpus, Retriever
from .bm25 import BM25Retriever
from .dense import DenseRetriever
from .graph import GraphRetriever

log = logging.getLogger("nlpinv.retrieval")
NAMES = ("bm25", "dense", "graph")


def make_retrievers(corpus: Corpus, cfg: dict, index_dir: str | Path | None = None, embed_fn: Callable | None = None,
                    names=NAMES) -> dict[str, Retriever]:
    makers = {"bm25": lambda: BM25Retriever(corpus, cfg, index_dir),
              "dense": lambda: DenseRetriever(corpus, cfg, index_dir, embed_fn),
              "graph": lambda: GraphRetriever(corpus, cfg)}
    return {n: makers[n]() for n in names}


def sync_indexes(store: Store, cfg: dict, index_dir: str | Path | None = None, embed_fn: Callable | None = None,
                 names=NAMES, include_duplicates: bool = False) -> dict[str, Retriever]:
    t0 = time.time()
    corpus = Corpus.from_store(store, cfg, include_duplicates)
    log.info("retrieval corpus: %d active chunks (%d chunks of duplicate docs skipped)", len(corpus), corpus.n_duplicate_chunks)
    rs = make_retrievers(corpus, cfg, index_dir, embed_fn, names)
    for n, r in rs.items():
        t1 = time.time()
        r.sync()
        log.info("%s ready (%.1fs)", n, time.time() - t1)
    log.info("indexes synced in %.1fs", time.time() - t0)
    return rs


def load_retrievers(cfg: dict, index_dir: str | Path | None = None, embed_fn: Callable | None = None,
                    names=NAMES, include_duplicates: bool = False) -> dict[str, Retriever]:
    """Load the store and return ready retrievers (syncing is cheap when nothing changed)."""
    store = Store(Path(index_dir or cfg["paths"]["index"]) / "store.jsonl")
    return sync_indexes(store, cfg, index_dir, embed_fn, names, include_duplicates)


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description="Sync the BM25 / dense / graph indexes with the store")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--only", nargs="*", choices=NAMES, default=list(NAMES))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_retrievers(load_config(a.config), names=tuple(a.only))


if __name__ == "__main__":
    main()
