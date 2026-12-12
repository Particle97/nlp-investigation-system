"""Retrieval metrics over gold evidence items (eval.gold). Pure functions; T11 reuses them.

A query has evidence items; each item has a set of gold chunk ids (any of them counts: copies of the same quote, or the two
chunks a quote spans). An item that matched no chunk stays in the denominator (it can never be retrieved).

  recall@k      share of the query's evidence items with at least one gold chunk in the top k
  mrr@k         1 / rank of the first top-k chunk that is gold for any item (0 if none)
  doc_recall@k  1 if any cited doc appears among the docs of the top k chunks, else 0
"""
from __future__ import annotations

from collections import defaultdict
from statistics import mean


def recall_at(ranked: list[str], items: list[set[str]], k: int) -> float:
    if not items:
        return 0.0
    top = set(ranked[:k])
    return sum(bool(g & top) for g in items) / len(items)


def mrr_at(ranked: list[str], items: list[set[str]], k: int) -> float:
    gold = set().union(*items) if items else set()
    for r, c in enumerate(ranked[:k], start=1):
        if c in gold:
            return 1.0 / r
    return 0.0


def doc_recall_at(ranked: list[str], gold_docs: set[str], k: int) -> float:
    return float(any(c.split("#")[0] in gold_docs for c in ranked[:k]))


def query_metrics(ranked: list[str], items: list[set[str]], gold_docs: set[str]) -> dict:
    return {"recall@5": recall_at(ranked, items, 5), "recall@8": recall_at(ranked, items, 8),
            "mrr@8": mrr_at(ranked, items, 8), "doc_recall@8": doc_recall_at(ranked, gold_docs, 8)}


def aggregate(per_query: list[dict], group_key: str = "type") -> dict:
    """Mean of every metric overall and per group. `per_query` rows: {group_key: ..., "metrics": {...}}."""
    def avg(rows):
        keys = rows[0]["metrics"].keys()
        return {k: round(mean(r["metrics"][k] for r in rows), 4) for k in keys} | {"n": len(rows)}
    groups = defaultdict(list)
    for r in per_query:
        groups[r[group_key]].append(r)
    return {"overall": avg(per_query), "by_" + group_key: {g: avg(rs) for g, rs in sorted(groups.items())}}
