"""Retrievers (T05): BM25 (from scratch), dense (FAISS flat/hnsw), entity graph; common `search(query, k, filters)`.

    from nlpinv.retrieval import load_retrievers
    r = load_retrievers(cfg)                      # builds / updates the indexes under paths.index as needed
    r["bm25"].search("Hornsea 2 capacity", k=8, filters={"period": 2023, "exclude_fmt": ["csv"]})
"""


def __getattr__(name):  # lazy, so `python -m nlpinv.retrieval.index` does not import the module twice
    if name in ("load_retrievers", "sync_indexes"):
        from . import index
        return getattr(index, name)
    raise AttributeError(name)
