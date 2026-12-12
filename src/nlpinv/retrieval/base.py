"""Shared retrieval plumbing: the corpus view, filters (incl. the T05 temporal filter) and the `Retriever` interface.

Corpus
  Built from the raw store records (`Store.entries`), not from `schema.Chunk`: the graph needs each chunk's `meta` and its
  doc's `meta.columns` for `enrich.ner.entities_of` (CSV/JSON row chunks store no entities).

Duplicates
  Docs with `duplicate_of` set (an exact copy, P16 -> P01) are never indexed and never returned, so the same evidence is not
  counted twice in BM25 statistics, RRF or contradiction checks. Docs with `meta["near_duplicate_of"]` (excerpts) are KEPT.
  Indexes are *synced* to the active chunk set (`Retriever.sync`), so a change of `duplicate_of` between builds is picked up
  even when no chunk was added or removed. Pass `include_duplicates=True` to `Corpus.from_store` to see everything.

Filters (`search(query, k, filters)`, all keys optional)
  doc_ids / exclude_doc_ids   lists of doc ids
  fmt / exclude_fmt           lists of formats, e.g. exclude_fmt=["csv"] drops the 103k C01 table rows
  doc_type                    list of doc types (the T04 classifier is only ~74% accurate: do not hard-filter on it by default)
  period                      year(s) such as 2023, "2023" or "2023-Q3" (a quarter is reduced to its year)
  period_mode                 "restrict" | "boost" (default `retrieval.temporal.mode`)

Temporal semantics
  effective_period(chunk) = chunk.period if present, else the year of doc.date, else none.
  restrict: keep only chunks whose effective year is in the requested years (chunks with neither are dropped).
  boost:    nothing is dropped. The retriever's candidate scores are divided by the best candidate score, then
            `chunk_match_boost` (explicit chunk.period match) or `doc_date_boost` (doc.date fallback match) is added.
            The reported score of a boosted hit is therefore on that normalised scale, not the retriever's raw scale.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..schema import Hit

_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
FILTER_KEYS = {"doc_ids", "exclude_doc_ids", "fmt", "exclude_fmt", "doc_type", "period", "period_mode"}
TABULAR = ("csv", "json")


def year_of(value) -> int:
    """First 4-digit year in a period/date string ('2023', '2023-Q3', '2024-08'), or 0 if there is none."""
    m = _YEAR.search(str(value)) if value else None
    return int(m.group(1)) if m else 0


def _as_list(v) -> list:
    return [] if v is None else list(v) if isinstance(v, (list, tuple, set)) else [v]


@dataclass
class Filters:
    doc_ids: set[str] | None = None
    exclude_doc_ids: set[str] = field(default_factory=set)
    fmt: set[str] | None = None
    exclude_fmt: set[str] = field(default_factory=set)
    doc_type: set[str] | None = None
    years: set[int] = field(default_factory=set)
    period_mode: str | None = None

    @staticmethod
    def parse(f: dict | "Filters" | None) -> "Filters":
        if isinstance(f, Filters):
            return f
        f = dict(f or {})
        bad = set(f) - FILTER_KEYS
        if bad:
            raise ValueError(f"unknown filter keys {sorted(bad)}; allowed: {sorted(FILTER_KEYS)}")
        years = {year_of(p) for p in _as_list(f.get("period"))}
        if 0 in years:
            raise ValueError(f"cannot read a year from period={f.get('period')!r}")
        mode = f.get("period_mode")
        if mode not in (None, "restrict", "boost"):
            raise ValueError("period_mode must be 'restrict' or 'boost'")
        s = lambda k: set(_as_list(f[k])) if f.get(k) is not None else None
        return Filters(s("doc_ids"), s("exclude_doc_ids") or set(), s("fmt"), s("exclude_fmt") or set(), s("doc_type"),
                       years, mode)


class Corpus:
    """Row-aligned view of the store: one row per chunk (duplicates excluded unless asked for)."""

    def __init__(self, rows: list[dict], docs: dict[str, dict], cfg: dict, include_duplicates: bool = False):
        self.cfg = cfg
        self.docs = docs
        keep = [r for r in rows if include_duplicates or not docs[r["doc_id"]].get("duplicate_of")]
        self.n_duplicate_chunks = len(rows) - len(keep)
        self.raw = keep
        self.chunk_ids = [r["chunk_id"] for r in keep]
        self.texts = [r["text"] for r in keep]
        self.id2row = {c: i for i, c in enumerate(self.chunk_ids)}
        self.doc_ids = np.array([r["doc_id"] for r in keep], dtype=object)
        self.fmts = np.array([docs[r["doc_id"]]["fmt"] for r in keep], dtype=object)
        self.doc_types = np.array([docs[r["doc_id"]].get("doc_type") or "" for r in keep], dtype=object)
        chunk_year = np.array([year_of(r.get("period")) for r in keep], dtype=np.int32)
        doc_year = np.array([year_of(docs[r["doc_id"]].get("date")) for r in keep], dtype=np.int32)
        self.eff_year = np.where(chunk_year > 0, chunk_year, doc_year)
        self.eff_src = np.where(chunk_year > 0, 1, np.where(doc_year > 0, 2, 0)).astype(np.int8)  # 1 chunk, 2 doc, 0 none

    def __len__(self) -> int:
        return len(self.chunk_ids)

    @classmethod
    def from_store(cls, store, cfg: dict, include_duplicates: bool = False) -> "Corpus":
        docs, rows = {}, []
        for e in store.entries.values():
            docs[e["doc"]["doc_id"]] = e["doc"]
            rows.extend(e["chunks"])
        return cls(rows, docs, cfg, include_duplicates)

    def doc_of(self, row: int) -> dict:
        return self.docs[self.doc_ids[row]]

    def mask(self, f: Filters, rows: np.ndarray | None = None) -> np.ndarray:
        """Boolean keep-mask over corpus rows (or over `rows` only). Applies metadata filters and, in restrict mode, the year."""
        sel = slice(None) if rows is None else rows
        doc_ids, fmts, dts, years = self.doc_ids[sel], self.fmts[sel], self.doc_types[sel], self.eff_year[sel]
        m = np.ones(len(doc_ids), dtype=bool)
        if f.doc_ids is not None:
            m &= np.isin(doc_ids, list(f.doc_ids))
        if f.exclude_doc_ids:
            m &= ~np.isin(doc_ids, list(f.exclude_doc_ids))
        if f.fmt is not None:
            m &= np.isin(fmts, list(f.fmt))
        if f.exclude_fmt:
            m &= ~np.isin(fmts, list(f.exclude_fmt))
        if f.doc_type is not None:
            m &= np.isin(dts, list(f.doc_type))
        if f.years and self.mode(f) == "restrict":
            m &= np.isin(years, list(f.years))
        return m

    def mode(self, f: Filters) -> str:
        return f.period_mode or self.cfg["retrieval"]["temporal"]["mode"]

    def boost(self, f: Filters, rows: np.ndarray | None = None) -> np.ndarray | None:
        """Additive period boost per row (boost mode only), else None."""
        if not f.years or self.mode(f) != "boost":
            return None
        t = self.cfg["retrieval"]["temporal"]
        sel = slice(None) if rows is None else rows
        hit = np.isin(self.eff_year[sel], list(f.years))
        src = self.eff_src[sel]
        return np.where(hit & (src == 1), t["chunk_match_boost"], np.where(hit & (src == 2), t["doc_date_boost"], 0.0))


class Retriever:
    """Interface: `search(query, k, filters) -> list[Hit]`. Subclasses set `name`, `ids` (indexed chunk ids) and implement
    `_candidates`. `sync(corpus)` makes the index hold exactly the corpus' chunk ids."""

    name = "base"

    def __init__(self, corpus: Corpus, cfg: dict):
        self.cfg = cfg
        self.corpus = corpus

    # -- subclasses -------------------------------------------------------
    @property
    def ids(self) -> list[str]:  # indexed chunk ids, in index order
        raise NotImplementedError

    def _candidates(self, query: str, pool: int, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(index positions, raw scores), best first, at most `pool`, only positions where `keep` (index order) is True."""
        raise NotImplementedError

    # -- shared -----------------------------------------------------------
    def attach(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self.rows = np.array([corpus.id2row[c] for c in self.ids], dtype=np.int64)

    def search(self, query: str, k: int | None = None, filters: dict | Filters | None = None) -> list[Hit]:
        k = k or self.cfg["retrieval"]["top_k"]
        f = Filters.parse(filters)
        keep = self.corpus.mask(f, self.rows)
        boost = self.corpus.boost(f, self.rows)
        pool = max(k, self.cfg["retrieval"]["temporal"]["pool"]) if boost is not None else k
        pos, raw = self._candidates(query, pool, keep)
        if len(pos) == 0:
            return []
        if boost is not None:
            top = float(raw.max())
            norm = raw / top if top > 0 else raw
            score = norm + boost[pos]
            order = np.argsort(-score, kind="stable")[:k]
            pos, score = pos[order], score[order]
        else:
            pos, score = pos[:k], raw[:k]
        ids = self.ids
        return [Hit(ids[p], float(s), self.name) for p, s in zip(pos, score)]


def top_positions(scores: np.ndarray, keep: np.ndarray, pool: int, positive_only: bool = True):
    """Best `pool` positions by score among `keep`, descending; ties broken by lower position (deterministic)."""
    ok = keep & (scores > 0) if positive_only else keep
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return idx, scores[idx]
    s = scores[idx]
    if len(idx) > pool:
        part = np.argpartition(-s, pool - 1)[:pool]
        idx, s = idx[part], s[part]
    order = np.lexsort((idx, -s))
    return idx[order], s[order]
