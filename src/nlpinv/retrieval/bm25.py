"""BM25 written from scratch: numpy + the standard library only (no rank_bm25, no sklearn, no search library).

Okapi BM25 (Robertson & Walker), with the Lucene/Robertson-Zaragoza IDF that cannot go negative:

    score(q, d) = sum over distinct terms t of q:   IDF(t) * tf(t,d) * (k1 + 1) / ( tf(t,d) + k1 * (1 - b + b * |d| / avgdl) )

    IDF(t) = ln( 1 + (N - n_t + 0.5) / (n_t + 0.5) )

    N      number of indexed chunks            n_t     chunks containing t (document frequency)
    tf     occurrences of t in d               |d|     length of d in tokens         avgdl   mean |d| over the index
    k1     term-frequency saturation: tf*(k1+1)/(tf+k1) rises steeply, then flattens toward k1+1 (k1=1.5 default)
    b      length normalisation: 0 = none, 1 = full; a chunk longer than average needs more occurrences to score the same

Query terms are used once each (a repeated query word does not count twice); words absent from the index score nothing.
Everything is incremental: `add` appends postings, `remove` marks a chunk dead and updates n_t / N / avgdl immediately,
`compact` reclaims the dead slots. `N`, `n_t` and `avgdl` always describe the live chunks only.

Layout: an inverted index, term id -> two parallel int arrays (chunk slot, tf), appended to as chunks arrive; per-slot
length and alive flag; per-slot list of its term ids so that removal can decrement n_t without re-tokenising.
`BM25Retriever` below plugs this into the common `search(query, k, filters)` interface.
"""
from __future__ import annotations

import hashlib
import logging
import pickle
import re
import unicodedata
from array import array
from collections import Counter
from pathlib import Path

import numpy as np

from .base import Corpus, Retriever, top_positions

log = logging.getLogger("nlpinv.retrieval.bm25")
FORMAT_VERSION = 2  # 2: stopwords are a set stored in the index, not a flag

_TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ß": "ss", "ł": "l", "Ł": "L"})
_TOKEN = re.compile(r"[0-9]+(?:[.,][0-9]+)+|[a-z0-9]+")  # '4,885' and '1.5' stay one token; words are alphanumeric runs


def tokenize(text: str, stopwords=None) -> list[str]:
    """Lowercase, strip diacritics (Orsted == Ørsted), split into alphanumeric tokens / numbers, drop `stopwords` (a
    collection of lowercase words, from `retrieval.bm25.stopword_list`; None = keep everything)."""
    t = unicodedata.normalize("NFKD", text.translate(_TRANSLIT))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    toks = _TOKEN.findall(t)
    return [w for w in toks if w not in stopwords] if stopwords else toks


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75, stopwords=None):
        self.k1, self.b = k1, b
        self.stopwords = frozenset(stopwords or ())  # part of the index: a different set means a different tokenisation
        self.vocab: dict[str, int] = {}
        self._post_slot: list[array] = []   # per term id: slots of the chunks containing it
        self._post_tf: list[array] = []     # per term id: tf in those chunks (parallel to _post_slot)
        self._df: list[int] = []            # per term id: live chunks containing it (n_t)
        self._len = array("i")              # per slot: chunk length in tokens
        self._alive = bytearray()           # per slot: 1 live / 0 removed
        self._terms: list[array] = []       # per slot: its distinct term ids (for removal)
        self._ids: list[str | None] = []    # per slot: external chunk id
        self._slot: dict[str, int] = {}     # chunk id -> slot (live chunks only)
        self.n_live = 0
        self.total_len = 0

    # ---- statistics -------------------------------------------------------
    @property
    def avgdl(self) -> float:
        return self.total_len / self.n_live if self.n_live else 0.0

    @property
    def n_dead(self) -> int:
        return len(self._ids) - self.n_live

    def idf(self, term: str) -> float:
        tid = self.vocab.get(term)
        n = self._df[tid] if tid is not None else 0
        return float(np.log(1.0 + (self.n_live - n + 0.5) / (n + 0.5)))

    def __contains__(self, chunk_id: str) -> bool:
        return chunk_id in self._slot

    def live_ids(self) -> list[str]:
        return [i for i in self._ids if i is not None]

    # ---- incremental updates ---------------------------------------------
    def add(self, ids: list[str], texts: list[str]) -> None:
        for cid, text in zip(ids, texts):
            if cid in self._slot:
                self.remove([cid])  # re-adding replaces the old version
            toks = tokenize(text, self.stopwords)
            slot = len(self._ids)
            tids = array("i")
            for term, tf in Counter(toks).items():
                tid = self.vocab.get(term)
                if tid is None:
                    tid = self.vocab[term] = len(self._df)
                    self._post_slot.append(array("i"))
                    self._post_tf.append(array("i"))
                    self._df.append(0)
                self._post_slot[tid].append(slot)
                self._post_tf[tid].append(tf)
                self._df[tid] += 1
                tids.append(tid)
            self._len.append(len(toks))
            self._alive.append(1)
            self._terms.append(tids)
            self._ids.append(cid)
            self._slot[cid] = slot
            self.n_live += 1
            self.total_len += len(toks)

    def remove(self, ids: list[str]) -> None:
        for cid in ids:
            slot = self._slot.pop(cid, None)
            if slot is None:
                continue
            self._alive[slot] = 0
            for tid in self._terms[slot]:
                self._df[tid] -= 1
            self._terms[slot] = array("i")
            self._ids[slot] = None
            self.n_live -= 1
            self.total_len -= self._len[slot]

    def compact(self) -> None:
        """Drop dead slots (postings of removed chunks) and renumber the live ones."""
        if not self.n_dead:
            return
        alive = np.frombuffer(self._alive, dtype=np.uint8).astype(bool)
        remap = np.full(len(alive), -1, dtype=np.int64)
        remap[alive] = np.arange(int(alive.sum()))
        for tid in range(len(self._df)):
            slots = np.frombuffer(self._post_slot[tid], dtype=np.intc).copy()
            tfs = np.frombuffer(self._post_tf[tid], dtype=np.intc).copy()
            ok = alive[slots]
            self._post_slot[tid] = array("i", remap[slots[ok]].astype(np.intc).tobytes())
            self._post_tf[tid] = array("i", tfs[ok].astype(np.intc).tobytes())
        keep = np.flatnonzero(alive)
        lens = np.frombuffer(self._len, dtype=np.intc)[keep]
        self._len = array("i", lens.astype(np.intc).tobytes())
        self._terms = [self._terms[i] for i in keep]
        self._ids = [self._ids[i] for i in keep]
        self._alive = bytearray(b"\x01" * len(keep))
        self._slot = {cid: i for i, cid in enumerate(self._ids)}

    # ---- scoring ----------------------------------------------------------
    def score(self, query: str) -> np.ndarray:
        """BM25 score of every slot (dead slots score 0), shape (n_slots,)."""
        scores = np.zeros(len(self._ids), dtype=np.float64)
        if not self.n_live:
            return scores
        alive = np.frombuffer(self._alive, dtype=np.uint8).astype(bool)
        dl = np.frombuffer(self._len, dtype=np.intc).astype(np.float64)
        avgdl = self.avgdl or 1.0
        for term in set(tokenize(query, self.stopwords)):
            tid = self.vocab.get(term)
            if tid is None or self._df[tid] == 0:
                continue
            slots = np.frombuffer(self._post_slot[tid], dtype=np.intc).astype(np.int64)
            tf = np.frombuffer(self._post_tf[tid], dtype=np.intc).astype(np.float64)
            idf = self.idf(term)
            denom = tf + self.k1 * (1.0 - self.b + self.b * dl[slots] / avgdl)
            s = idf * tf * (self.k1 + 1.0) / denom
            scores[slots] += np.where(alive[slots], s, 0.0)
        return scores

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Unfiltered top-k (chunk id, score), for use without the Retriever wrapper."""
        pos, sc = top_positions(self.score(query), np.frombuffer(self._alive, dtype=np.uint8).astype(bool), k)
        return [(self._ids[p], float(s)) for p, s in zip(pos, sc)]

    # ---- persistence ------------------------------------------------------
    def state(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"version": FORMAT_VERSION, "state": self.state(), "extra": extra or {}}, f, protocol=4)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> tuple["BM25", dict] | None:
        try:
            with open(path, "rb") as f:
                blob = pickle.load(f)
        except (OSError, pickle.UnpicklingError, EOFError):
            return None
        if blob.get("version") != FORMAT_VERSION:
            return None
        obj = cls.__new__(cls)
        obj.__dict__.update(blob["state"])
        return obj, blob["extra"]


def _text_key(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


class BM25Retriever(Retriever):
    """Filters + temporal handling around `BM25`. `k1`, `b` are read from config at query time (tuning needs no rebuild);
    tokenisation (`stopwords`) changes the index, so a change of it triggers a rebuild."""

    name = "bm25"
    FILE = "bm25.pkl"

    def __init__(self, corpus: Corpus, cfg: dict, index_dir: str | Path | None = None):
        super().__init__(corpus, cfg)
        bc = cfg["retrieval"]["bm25"]
        self.path = Path(index_dir or cfg["paths"]["index"]) / self.FILE
        self.bm25 = BM25(bc["k1"], bc["b"], self._stopwords(cfg))
        self.keys: dict[str, str] = {}   # chunk id -> hash of the indexed text, to notice edited chunks
        self.rows = np.zeros(0, dtype=np.int64)

    @staticmethod
    def _stopwords(cfg: dict) -> frozenset:
        bc = cfg["retrieval"]["bm25"]
        return frozenset(bc["stopword_list"]) if bc.get("stopwords") else frozenset()

    @property
    def ids(self) -> list[str]:
        return self.bm25._ids

    def sync(self, save: bool = True) -> dict:
        """Make the index hold exactly the corpus chunks (add new / changed, remove gone or duplicate), then persist."""
        c, bc = self.corpus, self.cfg["retrieval"]["bm25"]
        if self.path.exists():
            loaded = BM25.load(self.path)
            if loaded and loaded[0].stopwords == self._stopwords(self.cfg):
                self.bm25, extra = loaded
                self.keys = extra.get("keys", {})
        self.bm25.k1, self.bm25.b = bc["k1"], bc["b"]
        want = {cid: _text_key(t) for cid, t in zip(c.chunk_ids, c.texts)}
        gone = [cid for cid in self.bm25.live_ids() if cid not in want]
        stale = [cid for cid in self.bm25.live_ids() if cid in want and self.keys.get(cid) != want[cid]]
        self.bm25.remove(gone + stale)
        new_ids = [cid for cid in c.chunk_ids if cid not in self.bm25]  # new chunks and the edited ones just removed
        if new_ids:
            self.bm25.add(new_ids, [c.texts[c.id2row[i]] for i in new_ids])
        self.bm25.compact()
        self.keys = want
        self.attach(c)
        changed = bool(gone or stale or new_ids)
        if save and (changed or not self.path.exists()):
            self.bm25.save(self.path, {"keys": self.keys})
        stats = {"added": len(new_ids), "removed": len(gone), "replaced": len(stale), "live": self.bm25.n_live}
        log.info("bm25 sync: %s", stats)
        return stats

    def _candidates(self, query: str, pool: int, keep: np.ndarray):
        self.bm25.k1, self.bm25.b = self.cfg["retrieval"]["bm25"]["k1"], self.cfg["retrieval"]["bm25"]["b"]
        return top_positions(self.bm25.score(query), keep, pool)
