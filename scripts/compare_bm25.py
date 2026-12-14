"""Compare two BM25 index pickles by content (live chunk ids, lengths, df/idf, avgdl, scores on queries), not by bytes.

    python scripts/compare_bm25.py A/bm25.pkl B/bm25.pkl '["query 1", "query 2"]'

Used in T12 to check a fresh-clone build against data/index (reports/results/bm25_fresh_vs_main.json).
"""
import json, sys
import numpy as np
from nlpinv.retrieval.bm25 import BM25

a, _ = BM25.load(sys.argv[1])
b, _ = BM25.load(sys.argv[2])
queries = json.loads(sys.argv[3])


def view(m):
    alive = np.frombuffer(m._alive, dtype=np.uint8).astype(bool)
    ln = np.frombuffer(m._len, dtype=np.intc)
    live = {m._ids[i]: int(ln[i]) for i in range(len(m._ids)) if alive[i]}
    df = {t: int(m._df[i]) for t, i in m.vocab.items() if m._df[i] > 0}
    return alive, live, df


aa, la, dfa = view(a)
ab, lb, dfb = view(b)
out = {"slots": [len(a._ids), len(b._ids)], "live": [len(la), len(lb)], "same_live_ids": la.keys() == lb.keys(),
       "same_doc_lengths": la == lb, "n_live": [a.n_live, b.n_live], "avgdl": [a.avgdl, b.avgdl],
       "k1_b": [[a.k1, a.b], [b.k1, b.b]], "same_stopwords": a.stopwords == b.stopwords,
       "vocab_terms_with_df": [len(dfa), len(dfb)], "same_df": dfa == dfb}
out["max_idf_diff"] = max(abs(a.idf(t) - b.idf(t)) for t in dfa) if dfa == dfb else None
qres = []
for q in queries:
    sa, sb = a.score(q), b.score(q)
    ma = {a._ids[i]: sa[i] for i in range(len(a._ids)) if aa[i]}
    mb = {b._ids[i]: sb[i] for i in range(len(b._ids)) if ab[i]}
    diff = max(abs(ma[k] - mb[k]) for k in ma)
    ta = [x for x, _ in a.search(q, 10)]
    tb = [x for x, _ in b.search(q, 10)]
    qres.append({"q": q, "max_abs_score_diff": float(diff), "same_top10": ta == tb})
out["queries"] = qres
out["identical_content"] = bool(out["same_live_ids"] and out["same_doc_lengths"] and out["same_df"]
                                and abs(a.avgdl - b.avgdl) < 1e-9 and all(r["same_top10"] and r["max_abs_score_diff"] < 1e-9 for r in qres))
print(json.dumps(out, indent=1, default=str))
