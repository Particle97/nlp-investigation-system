"""Dense retrieval: sentence-transformers embeddings (L2-normalised, so inner product = cosine) + a FAISS index.

`retrieval.index_type` (config.yaml):
  flat   IndexFlatIP, exact search: scans every vector (110k x 384 floats: ~10-20 ms/query on CPU)
  hnsw   IndexHNSWFlat, approximate: a navigable small-world graph (M links/node, `ef_construction` at build,
         `ef_search` candidates at query). Faster per query, may miss true neighbours; the recall/latency trade-off is
         what T11 reports (`python -m nlpinv.retrieval.compare` gives the quick flat-vs-hnsw check on dev queries).

Incremental: embeddings are cached in `<index>/dense/emb.npy` keyed by (chunk id, hash of its text, model name). `sync` embeds
only chunks that are new or whose text changed, then (re)builds the FAISS index from the cached matrix when the set of chunks
changed. HNSW cannot delete vectors and Flat deletion shifts positions, so rebuilding from the cache is the simple, correct
choice: it costs seconds (flat) to about a minute (hnsw) but never re-embeds.

Filters: a FAISS ID selector (IDSelectorBatch) restricts the search to allowed positions. If HNSW then returns fewer than
`pool` results (a very selective filter starves graph search) the search falls back to exact scoring over the allowed rows.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Callable

import numpy as np

from .base import Corpus, Retriever

log = logging.getLogger("nlpinv.retrieval.dense")


def _text_key(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def _ids_digest(ids: list[str]) -> str:
    h = hashlib.blake2b(digest_size=12)
    for i in ids:
        h.update(i.encode("utf-8") + b"\n")
    return h.hexdigest()


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, corpus: Corpus, cfg: dict, index_dir: str | Path | None = None,
                 embed_fn: Callable[[list[str]], np.ndarray] | None = None, index_type: str | None = None):
        super().__init__(corpus, cfg)
        rc = cfg["retrieval"]
        self.index_type = index_type or rc["index_type"]
        if self.index_type not in ("flat", "hnsw"):
            raise ValueError(f"retrieval.index_type must be flat or hnsw, got {self.index_type!r}")
        self.model = cfg["models"]["embedding"]
        self.dir = Path(index_dir or cfg["paths"]["index"]) / "dense"
        bs = rc.get("embed_batch_size", 64)
        if embed_fn is None:
            from ..models import embed
            embed_fn = lambda texts: embed(texts, self.model, batch_size=bs)
        self.embed_fn = embed_fn
        self._ids: list[str] = []
        self.emb = np.zeros((0, 0), dtype=np.float32)
        self.index = None
        self.rows = np.zeros(0, dtype=np.int64)

    @property
    def ids(self) -> list[str]:
        return self._ids

    # ---- cache -------------------------------------------------------------
    def _load_cache(self):
        meta_p, emb_p = self.dir / "meta.json", self.dir / "emb.npy"
        if not (meta_p.exists() and emb_p.exists()):
            return {}, np.zeros((0, 0), dtype=np.float32)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("model") != self.model:
            log.info("embedding model changed (%s -> %s): cache ignored", meta.get("model"), self.model)
            return {}, np.zeros((0, 0), dtype=np.float32)
        emb = np.load(emb_p)  # not memory-mapped: on Windows a mapped file cannot be replaced when the cache is rewritten
        return {cid: (key, i) for i, (cid, key) in enumerate(zip(meta["ids"], meta["keys"]))}, emb

    def _save_cache(self, ids: list[str], keys: list[str], emb: np.ndarray):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / "emb.tmp.npy"
        np.save(tmp, np.ascontiguousarray(emb, dtype=np.float32))
        tmp.replace(self.dir / "emb.npy")
        (self.dir / "meta.json").write_text(json.dumps({"model": self.model, "ids": ids, "keys": keys}), encoding="utf-8")

    # ---- sync --------------------------------------------------------------
    def sync(self, save: bool = True) -> dict:
        c = self.corpus
        ids = list(c.chunk_ids)
        keys = [_text_key(t) for t in c.texts]
        cached, old = self._load_cache()
        reuse = [(i, cached[cid][1]) for i, (cid, k) in enumerate(zip(ids, keys)) if cid in cached and cached[cid][0] == k]
        have = {i for i, _ in reuse}
        todo = [i for i in range(len(ids)) if i not in have]
        dim = old.shape[1] if old.size else None
        emb = None
        if reuse:
            dst, src = zip(*reuse)
            first = np.asarray(old[list(src)], dtype=np.float32)
            dim = first.shape[1]
            emb = np.zeros((len(ids), dim), dtype=np.float32)
            emb[list(dst)] = first
        block_size = int(self.cfg["retrieval"]["embed_checkpoint_chunks"])  # chunks embedded between cache checkpoints
        for start in range(0, len(todo), block_size):
            block = todo[start:start + block_size]
            vec = np.asarray(self.embed_fn([c.texts[i] for i in block]), dtype=np.float32)
            if emb is None:
                dim = vec.shape[1]
                emb = np.zeros((len(ids), dim), dtype=np.float32)
            emb[block] = vec
            done = sorted(have | set(todo[:start + len(block)]))
            have_now = done
            log.info("dense: embedded %d / %d new chunks", min(start + block_size, len(todo)), len(todo))
            if save:  # checkpoint: an interrupted run keeps what is done
                self._save_cache([ids[i] for i in have_now], [keys[i] for i in have_now], emb[have_now])
        if emb is None:
            emb = np.zeros((0, 0), dtype=np.float32)
        same_set = (ids == list(cached)) if cached else False
        self._ids, self.emb = ids, emb
        if save and (todo or not same_set or len(cached) != len(ids)):
            self._save_cache(ids, keys, emb)
        self._build_or_load_index(ids, save)
        self.attach(c)
        stats = {"embedded": len(todo), "reused": len(reuse), "index": self.index_type, "live": len(ids)}
        log.info("dense sync: %s", stats)
        return stats

    def _index_paths(self, ids: list[str]):
        tag = f"{self.index_type}.faiss"
        return self.dir / tag, self.dir / f"{self.index_type}.digest"

    def _build_or_load_index(self, ids: list[str], save: bool):
        import faiss
        if not len(ids):
            self.index = None
            return
        path, dpath = self._index_paths(ids)
        digest = _ids_digest(ids) + "|" + self.model + "|" + json.dumps(self.cfg["retrieval"]["hnsw"], sort_keys=True) \
            if self.index_type == "hnsw" else _ids_digest(ids) + "|" + self.model
        if path.exists() and dpath.exists() and dpath.read_text() == digest:
            self.index = faiss.read_index(str(path))
        else:
            d = self.emb.shape[1]
            if self.index_type == "flat":
                self.index = faiss.IndexFlatIP(d)
            else:
                h = self.cfg["retrieval"]["hnsw"]
                self.index = faiss.IndexHNSWFlat(d, int(h["M"]), faiss.METRIC_INNER_PRODUCT)
                self.index.hnsw.efConstruction = int(h["ef_construction"])
            self.index.add(self.emb)
            if save:
                self.dir.mkdir(parents=True, exist_ok=True)
                faiss.write_index(self.index, str(path))
                dpath.write_text(digest)
        if self.index_type == "hnsw":
            self.index.hnsw.efSearch = int(self.cfg["retrieval"]["hnsw"]["ef_search"])

    # ---- search ------------------------------------------------------------
    def encode_query(self, query: str) -> np.ndarray:
        return np.asarray(self.embed_fn([query]), dtype=np.float32).reshape(1, -1)

    def exact(self, q: np.ndarray, pool: int, keep: np.ndarray):
        """Exact cosine top-`pool` over the allowed positions (also the fallback and the ground truth for recall checks)."""
        allowed = np.flatnonzero(keep)
        if not len(allowed):
            return allowed, np.zeros(0, dtype=np.float32)
        s = self.emb[allowed] @ q[0]
        top = np.argsort(-s, kind="stable")[:pool]
        return allowed[top], s[top]

    def _candidates(self, query: str, pool: int, keep: np.ndarray):
        if self.index is None:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        import faiss
        q = self.encode_query(query)
        n_allowed = int(keep.sum())
        if n_allowed == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        pool = min(pool, n_allowed)
        if keep.all():
            D, I = self.index.search(q, pool)
        else:
            sel = faiss.IDSelectorBatch(np.flatnonzero(keep).astype(np.int64))
            params = (faiss.SearchParametersHNSW(sel=sel, efSearch=int(self.cfg["retrieval"]["hnsw"]["ef_search"]))
                      if self.index_type == "hnsw" else faiss.SearchParameters(sel=sel))
            D, I = self.index.search(q, pool, params=params)
        ok = I[0] >= 0
        if ok.sum() < pool:  # selective filter starved the graph search
            return self.exact(q, pool, keep)
        return I[0][ok].astype(np.int64), D[0][ok].astype(np.float64)
