"""T11 resource / design experiments for exam §G, on eval/dev.jsonl ONLY (test paths are refused by run_eval.load_queries).

  python -m nlpinv.eval.experiments index        flat (exact) vs HNSW (approximate) dense index: recall, latency, build time
  python -m nlpinv.eval.experiments embedding    all-MiniLM-L6-v2 vs BAAI/bge-small-en-v1.5, dense index over TEXT chunks
  python -m nlpinv.eval.experiments chunks       chunk size 128 / 256 / 512 for TEXT documents (pdf / html / txt)
  python -m nlpinv.eval.experiments check        re-hash data/index and compare with reports/results/data_index_hashes_before.json
  python -m nlpinv.eval.experiments summary      tables + figures from every dev result (eval.summary)

Rules (author's instructions for T11):
- Experiment indexes are built under data/sweep_index/ only; data/index is only READ (its caches are copied, never written:
  every retriever on the main index is synced with save=False). `check` proves data/index is unchanged.
- Chunk size and embedding sweeps change TEXT documents only; CSV / JSON row chunks stay exactly as in the main index
  (106,412 of the 109,380 chunks are table rows). Chunk size keeps the main overlap ratio (32/256 = 1/8): 128/16, 512/64.
  BM25 + dense only (graph relations are not rebuilt for sweep stores).
- Embedding sweep: the dense index holds the text chunks only, for BOTH models (rows would otherwise need a second
  embedding space); BM25 and graph run over the whole main corpus as usual.
- One experiment per process, small embedding batches (16), GPU memory released at the end.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import shutil
import time
from pathlib import Path

R = Path("reports/results")
SWEEP = Path("data/sweep_index")
HASHES = R / "data_index_hashes_before.json"
CHUNK_SIZES = (128, 256, 512)
EMBEDDINGS = ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5")
RET_STRATEGIES = ("bm25", "dense", "hybrid", "routed")
KS = (3, 5, 8, 10)
ROW_FMTS = ("csv", "json")
EMBED_BATCH = 16
log = logging.getLogger("nlpinv.eval.experiments")


def dir_mb(p: Path) -> float:
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20, 1) if p.exists() else 0.0


def sweep_dir(name: str, main: Path) -> Path:
    d = SWEEP / name
    if main.resolve() in d.resolve().parents or d.resolve() == main.resolve():
        raise SystemExit("experiment indexes must not be inside data/index")
    d.mkdir(parents=True, exist_ok=True)
    return d


def copy_caches(main: Path, dst: Path, bm25: bool = True) -> None:
    """Copy the main embedding cache (and BM25 index) so only new / changed chunks are processed. Source is read only."""
    (dst / "dense").mkdir(parents=True, exist_ok=True)
    for f in ("emb.npy", "meta.json"):
        if not (dst / "dense" / f).exists():
            shutil.copy2(main / "dense" / f, dst / "dense" / f)
    if bm25 and not (dst / "bm25.pkl").exists():
        shutil.copy2(main / "bm25.pkl", dst / "bm25.pkl")


def exp_cfg(cfg: dict) -> dict:
    c = copy.deepcopy(cfg)
    c["retrieval"]["embed_batch_size"] = EMBED_BATCH
    return c


def free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main_corpus(cfg: dict):
    from ..ingest.store import Store
    from ..retrieval.base import Corpus
    return Corpus.from_store(Store(Path(cfg["paths"]["index"]) / "store.jsonl"), cfg)


def read_only_bm25_graph(corpus, cfg: dict):
    from ..retrieval.bm25 import BM25Retriever
    from ..retrieval.graph import GraphRetriever
    main = Path(cfg["paths"]["index"])
    bm25 = BM25Retriever(corpus, cfg, main); bm25.sync(save=False)
    graph = GraphRetriever(corpus, cfg); graph.sync(save=False)
    return bm25, graph


# ---- flat vs HNSW ----------------------------------------------------------------------------------------
def exp_index(cfg: dict) -> dict:
    from ..retrieval.dense import DenseRetriever
    from ..retrieval.router import Router
    from .run_eval import load_queries, retrieval_eval
    cfg = exp_cfg(cfg)
    queries = load_queries("dev")
    main = Path(cfg["paths"]["index"])
    corpus = main_corpus(cfg)
    bm25, graph = read_only_bm25_graph(corpus, cfg)
    out = {"source": "eval/dev.jsonl", "chunks": len(corpus), "hnsw": cfg["retrieval"]["hnsw"], "ks": list(KS), "types": {},
           "index_dirs": {}, "reused": "reports/results/flat_vs_hnsw_dev.json (top-8 overlap with exact search, ef_search sweep; "
                                       "16 older dev queries)"}
    for it in ("flat", "hnsw"):
        c = copy.deepcopy(cfg)
        c["retrieval"]["index_type"] = it
        d = sweep_dir(f"index_{it}", main)
        copy_caches(main, d, bm25=False)
        dense = DenseRetriever(corpus, c, d, index_type=it)
        t0 = time.time()
        dense.sync()
        build_s = round(time.time() - t0, 1)
        router = Router({"bm25": bm25, "dense": dense, "graph": graph}, c)
        res = retrieval_eval(router, queries, ("dense", "routed"), KS)
        f = d / "dense" / f"{it}.faiss"
        out["types"][it] = {"load_and_build_s": build_s, "index_mb": round(f.stat().st_size / 2**20, 1), "retrieval": res}
        out["index_dirs"][it] = d.as_posix()
        print(it, {s: res["strategies"][s]["overall"]["recall@8"] for s in ("dense", "routed")},
              {s: res["strategies"][s]["latency_ms"]["p50"] for s in ("dense", "routed")}, flush=True)
        del dense, router
        free_gpu()
    return out


# ---- embedding model (text chunks) ---------------------------------------------------------------------------
def exp_embedding(cfg: dict) -> dict:
    from .. import models
    from ..retrieval.base import Corpus
    from ..retrieval.dense import DenseRetriever
    from ..retrieval.router import Router
    from .run_eval import load_queries, retrieval_eval
    cfg = exp_cfg(cfg)
    queries = load_queries("dev")
    main = Path(cfg["paths"]["index"])
    corpus = main_corpus(cfg)
    bm25, graph = read_only_bm25_graph(corpus, cfg)
    text_rows = [r for r in corpus.raw if corpus.docs[r["doc_id"]]["fmt"] not in ROW_FMTS]
    text = Corpus(text_rows, corpus.docs, cfg)
    out = {"source": "eval/dev.jsonl", "chunks_all": len(corpus), "chunks_text_in_dense": len(text),
           "strategies": ["dense", "hybrid", "routed"], "ks": list(KS), "models": {},
           "note": "dense index over the TEXT chunks only (pdf/html) for both models; BM25 and graph over all chunks; "
                   "256-token chunks of the main store. bge-small is used without its query instruction prefix "
                   "(v1.5 is documented to work without it). Gold items in CSV rows are reachable only through BM25/graph "
                   "in both arms."}
    for name in EMBEDDINGS:
        c = copy.deepcopy(cfg)
        c["models"]["embedding"] = name
        d = sweep_dir("emb_" + name.split("/")[-1], main)
        if name == cfg["models"]["embedding"]:
            copy_caches(main, d, bm25=False)          # MiniLM text embeddings reused from the main cache
        dense = DenseRetriever(text, c, d)
        t0 = time.time()
        stats = dense.sync()
        sync_s = round(time.time() - t0, 1)
        router = Router({"bm25": bm25, "dense": dense, "graph": graph}, c)
        res = retrieval_eval(router, queries, ("dense", "hybrid", "routed"), KS)
        m = models.get_embedder(name)
        out["models"][name] = {"dim": int(dense.emb.shape[1]), "max_seq_length": m.max_seq_length,
                               "params_m": round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
                               "embedded_now": stats["embedded"], "sync_s": sync_s,
                               "embed_chunks_per_s": round(stats["embedded"] / sync_s, 1) if stats["embedded"] else None,
                               "dense_dir_mb": dir_mb(d / "dense"), "index_dir": d.as_posix(), "retrieval": res}
        print(name, {s: res["strategies"][s]["overall"]["recall@8"] for s in ("dense", "hybrid", "routed")}, flush=True)
        del dense, router
        free_gpu()
    return out


# ---- chunk size (text documents) -----------------------------------------------------------------------------
def chunk_cfg(cfg: dict, size: int) -> dict:
    c = exp_cfg(cfg)
    ratio = cfg["chunking"]["overlap_tokens"] / cfg["chunking"]["size_tokens"]
    c["chunking"]["size_tokens"] = size
    c["chunking"]["overlap_tokens"] = int(round(size * ratio))
    return c


def build_text_store(c: dict, main: Path, d: Path) -> dict:
    """Sweep store: text files re-parsed and re-chunked at c's size; CSV / JSON entries copied unchanged from the main
    store. Doc-level flags (duplicate_of, doc_type) copied from the main store."""
    from ..ingest.build import _load_sources, ingest_setup
    from ..ingest.parsers import parse
    from ..ingest.pipeline import make_chunks
    from ..ingest.store import Store
    su = ingest_setup(c)
    sources = _load_sources(Path(c["paths"]["sources"]))
    mstore = Store(main / "store.jsonl")
    store = Store(d / "store.jsonl")
    store.entries = {}
    raw = Path(c["paths"]["raw"])
    t0 = time.time()
    n_text = 0
    for name, e in sorted(mstore.entries.items()):
        if e["doc"]["fmt"] in ROW_FMTS:
            store.entries[name] = copy.deepcopy(e)
            continue
        p = raw / name
        src = sources.get(name, {})
        parsed = parse(p, doc_id=src.get("doc_id"), pub_date=src.get("pub_date"))
        chunks = make_chunks(parsed, su["size"], su["overlap"], su["count"], su["period_rules"])
        parsed.doc.meta["chunk_counter"] = su["counter_used"]
        store.put(name, e["doc"].get("sha256", ""), su["params"], parsed.doc, chunks)
        for k in ("duplicate_of", "doc_type"):
            if e["doc"].get(k):
                store.entries[name]["doc"][k] = e["doc"][k]
        n_text += len(chunks)
    store.save()
    return {"parse_chunk_s": round(time.time() - t0, 1), "text_chunks": n_text}


def exp_chunks(cfg: dict) -> dict:
    from .. import models
    from ..ingest.store import Store
    from ..retrieval.base import Corpus
    from ..retrieval.bm25 import BM25Retriever
    from ..retrieval.dense import DenseRetriever
    from ..retrieval.router import Router
    from .run_eval import load_queries, retrieval_eval
    queries = load_queries("dev")
    main = Path(cfg["paths"]["index"])
    out = {"source": "eval/dev.jsonl", "retrievers": "bm25 + dense (no graph: relations are not rebuilt for sweep stores)",
           "scope": "text documents (pdf/html) re-chunked; CSV/JSON row chunks identical to the main index",
           "strategies": list(RET_STRATEGIES), "ks": list(KS), "embedding": cfg["models"]["embedding"],
           "embedding_max_seq_length": models.get_embedder(cfg["models"]["embedding"]).max_seq_length, "sizes": {}}
    for size in CHUNK_SIZES:
        c = chunk_cfg(cfg, size)
        if size == cfg["chunking"]["size_tokens"]:
            corpus = main_corpus(c)
            bm25 = BM25Retriever(corpus, c, main); bm25.sync(save=False)
            d = sweep_dir("c256", main)
            copy_caches(main, d, bm25=False)
            info = {"parse_chunk_s": None, "text_chunks": sum(corpus.docs[r["doc_id"]]["fmt"] not in ROW_FMTS for r in corpus.raw)}
            bm25_mb = round((main / "bm25.pkl").stat().st_size / 2**20, 1)
        else:
            d = sweep_dir(f"c{size}", main)
            copy_caches(main, d)
            info = build_text_store(c, main, d)
            corpus = Corpus.from_store(Store(d / "store.jsonl"), c)
            bm25 = BM25Retriever(corpus, c, d)
            t0 = time.time(); bm25.sync(); info["bm25_sync_s"] = round(time.time() - t0, 1)
            bm25_mb = round((d / "bm25.pkl").stat().st_size / 2**20, 1)
        dense = DenseRetriever(corpus, c, d)
        t0 = time.time()
        st = dense.sync()
        info.update(dense_sync_s=round(time.time() - t0, 1), embedded_now=st["embedded"])
        router = Router({"bm25": bm25, "dense": dense}, c)
        res = retrieval_eval(router, queries, RET_STRATEGIES, KS)
        out["sizes"][str(size)] = dict(info, overlap=c["chunking"]["overlap_tokens"], chunks=len(corpus), index_dir=d.as_posix(),
                                       index_mb=round(dir_mb(d / "dense") + bm25_mb, 1), retrieval=res)
        print(size, len(corpus), info, {s: res["strategies"][s]["overall"]["recall@8"] for s in RET_STRATEGIES}, flush=True)
        del router, dense, bm25, corpus
        free_gpu()
    return out


# ---- data/index integrity ------------------------------------------------------------------------------------
def hash_tree(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            out[p.as_posix()] = {"sha256": h.hexdigest(), "bytes": p.stat().st_size}
    return out


def check_index(cfg: dict) -> dict:
    before = json.loads(HASHES.read_text(encoding="utf-8"))
    now = hash_tree(Path(cfg["paths"]["index"]))
    b = before["files"]
    res = {"before_taken": before["taken"], "checked": time.strftime("%Y-%m-%d %H:%M:%S"), "files_before": len(b),
           "files_now": len(now), "changed": sorted(k for k in b if k in now and now[k]["sha256"] != b[k]["sha256"]),
           "missing": sorted(k for k in b if k not in now), "added": sorted(k for k in now if k not in b)}
    res["unchanged"] = not (res["changed"] or res["missing"] or res["added"])
    (R / "data_index_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))
    return res


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["chunks", "embedding", "index", "check", "summary"])
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", force=True)
    cfg = load_config(a.config)
    R.mkdir(parents=True, exist_ok=True)
    if a.what == "summary":
        from .summary import summarise
        summarise(cfg)
        return
    if a.what == "check":
        check_index(cfg)
        return
    fn = {"chunks": exp_chunks, "embedding": exp_embedding, "index": exp_index}[a.what]
    t0 = time.time()
    out = fn(cfg)
    out["wall_s"] = round(time.time() - t0, 1)
    p = R / f"exp_{'chunk_size' if a.what == 'chunks' else a.what}_dev.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("wrote", p)
    free_gpu()


if __name__ == "__main__":
    main()
