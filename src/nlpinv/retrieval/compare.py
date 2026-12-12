"""Quick exact-vs-approximate check: `python -m nlpinv.retrieval.compare` (dev queries only, never eval/test.jsonl).

For every question in eval/dev.jsonl, the HNSW top-k is compared with the exact (Flat) top-k of the same embeddings:
overlap@k = |hnsw ∩ flat| / k, averaged over queries, plus mean query latency and index build time of each.
Writes reports/results/flat_vs_hnsw_dev.json. T11 runs the full study (more queries, ef_search sweep, effect on answers).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from ..ingest.build import load_config
from ..ingest.store import Store
from .base import Corpus
from .dense import DenseRetriever

DEV = "eval/dev.jsonl"


def run(cfg: dict, k: int = 8, dev_path: str = DEV, out: str = "reports/results/flat_vs_hnsw_dev.json") -> dict:
    if Path(dev_path).name == "test.jsonl":
        raise ValueError("eval/test.jsonl is test-only: nothing is tuned or compared on it")
    queries = [json.loads(l)["question"] for l in open(dev_path, encoding="utf-8") if l.strip()]
    index_dir = Path(cfg["paths"]["index"])
    corpus = Corpus.from_store(Store(index_dir / "store.jsonl"), cfg)
    res: dict = {"queries": len(queries), "k": k, "chunks": len(corpus), "embedding_model": cfg["models"]["embedding"],
                 "hnsw": cfg["retrieval"]["hnsw"], "source": dev_path}
    tops, lat, dense = {}, {}, {}
    for t in ("flat", "hnsw"):
        d = dense[t] = DenseRetriever(corpus, cfg, index_dir, index_type=t)
        t0 = time.time()
        d.sync(save=False)  # embeddings come from the cache; the index is built (or loaded) here
        res[f"{t}_sync_s"] = round(time.time() - t0, 2)
        d.search(queries[0], k)  # warm-up (model load, first query)
        times, top = [], []
        for q in queries:
            t1 = time.perf_counter()
            hits = d.search(q, k)
            times.append(time.perf_counter() - t1)
            top.append([h.chunk_id for h in hits])
        tops[t], lat[t] = top, times
        res[f"{t}_ms_per_query"] = round(1000 * float(np.mean(times)), 2)  # includes encoding the query
    ov = [len(set(a) & set(b)) / k for a, b in zip(tops["flat"], tops["hnsw"])]
    res["overlap_at_k_mean"] = round(float(np.mean(ov)), 4)
    res["overlap_at_k_min"] = round(float(np.min(ov)), 4)
    res["top1_agree"] = round(float(np.mean([a[0] == b[0] for a, b in zip(tops["flat"], tops["hnsw"]) if a and b])), 4)
    # ef_search sweep: overlap of the raw HNSW top-k with the exact top-k, and index-search time (query embedding excluded)
    V = np.vstack([dense["flat"].encode_query(q) for q in queries])
    _, I0 = dense["flat"].index.search(V, k)
    sweep, hn = [], dense["hnsw"].index
    for ef in (16, 32, 64, 128, 256, 512, 1024):
        hn.hnsw.efSearch = ef
        t1 = time.perf_counter()
        _, I = hn.search(V, k)
        ms = 1000 * (time.perf_counter() - t1) / len(queries)
        sweep.append({"ef_search": ef, "overlap_at_k": round(float(np.mean([len(set(I[i]) & set(I0[i])) / k for i in range(len(queries))])), 4),
                      "ms_per_query": round(ms, 2)})
    t1 = time.perf_counter()
    dense["flat"].index.search(V, k)
    res["flat_index_ms_per_query"] = round(1000 * (time.perf_counter() - t1) / len(queries), 2)
    res["ef_search_sweep"] = sweep
    hn.hnsw.efSearch = int(cfg["retrieval"]["hnsw"]["ef_search"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("-k", type=int, default=8)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(json.dumps(run(load_config(a.config), a.k), indent=2))


if __name__ == "__main__":
    main()
