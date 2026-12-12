"""Fusion of ranked lists from several retrievers (T06).

Reciprocal Rank Fusion (Cormack et al., 2009), weighted:
    rrf(d) = sum over retrievers r that returned d of  w_r / (k + rank_r(d))        rank starts at 1
  Uses ranks only, so BM25 scores (unbounded), cosine similarities and graph idf sums never have to be put on one scale.
  k (`retrieval.rrf_k`, 60 as in the paper) flattens the curve: rank 1 vs rank 2 differ little, a document found by two
  retrievers beats one found high by a single retriever. A fused score is NOT a relevance probability: never threshold it
  (T10 abstains with NLI / coverage instead).

Min-max score averaging (ablation, not the baseline):
    mm(d) = sum over r of  w_r * (s_r(d) - min_r) / (max_r - min_r)      (0 when r did not return d; 1 when max_r == min_r)
  Sensitive to the score distribution of each list (one outlier squeezes the rest towards 0), which is why RRF is the default.

Table-row cap: after fusion at most `cap` CSV/JSON row chunks are kept in the top-k (the rest of the list moves up).
9 of 35 sources are tables and their ~100k one-row chunks would otherwise fill the top-k on any query mentioning a country.
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

from ..schema import Hit

METHODS = ("rrf", "minmax")


def rrf(runs: Mapping[str, Sequence[Hit]], weights: Mapping[str, float] | None = None, k: int = 60) -> list[Hit]:
    """Weighted RRF over named ranked lists. Retrievers with weight 0 (or missing from `weights`) are ignored."""
    scores: dict[str, float] = {}
    for name, hits in runs.items():
        w = 1.0 if weights is None else float(weights.get(name, 0.0))
        if w <= 0:
            continue
        for rank, h in enumerate(hits, start=1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + w / (k + rank)
    return _sorted(scores)


def minmax(runs: Mapping[str, Sequence[Hit]], weights: Mapping[str, float] | None = None) -> list[Hit]:
    """Weighted sum of per-list min-max normalised scores."""
    scores: dict[str, float] = {}
    for name, hits in runs.items():
        w = 1.0 if weights is None else float(weights.get(name, 0.0))
        if w <= 0 or not hits:
            continue
        lo, hi = min(h.score for h in hits), max(h.score for h in hits)
        for h in hits:
            norm = (h.score - lo) / (hi - lo) if hi > lo else 1.0
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + w * norm
    return _sorted(scores)


def fuse(runs: Mapping[str, Sequence[Hit]], weights: Mapping[str, float] | None = None, method: str = "rrf",
         rrf_k: int = 60) -> list[Hit]:
    if method == "rrf":
        return rrf(runs, weights, rrf_k)
    if method == "minmax":
        return minmax(runs, weights)
    raise ValueError(f"unknown fusion method {method!r}; allowed: {METHODS}")


def cap_rows(hits: Sequence[Hit], k: int, is_table: Callable[[str], bool], cap: int | None) -> tuple[list[Hit], int]:
    """First `k` hits with at most `cap` table rows (None = no cap). Returns (hits, number of table rows skipped)."""
    out, n_tab, skipped = [], 0, 0
    for h in hits:
        if len(out) >= k:
            break
        if cap is not None and is_table(h.chunk_id):
            if n_tab >= cap:
                skipped += 1
                continue
            n_tab += 1
        out.append(h)
    return out, skipped


def _sorted(scores: dict[str, float]) -> list[Hit]:
    # ties broken by chunk id so the order is deterministic
    return [Hit(c, s, "fused") for c, s in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]
