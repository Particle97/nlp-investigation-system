"""Leakage check (T07): training and paraphrase-eval intent queries vs eval/dev.jsonl and eval/test.jsonl questions,
and paraphrase-eval queries vs the training queries (the paraphrase set must be held out from training too).

eval/test.jsonl is read ONLY here, only its `question` field, and only to look for overlap; nothing is tuned on it.
A hit of a TRAINING query against dev/test fails the check (exit code 1; training leakage). Hits of the paraphrase
evaluation set (vs dev/test or vs train) are reported, not failed or dropped: they flag eval items to score separately.
Hit criteria:
  exact      equal after normalisation (lowercase, ASCII-fold, punctuation dropped, whitespace collapsed)
  jaccard    content-token Jaccard (stopwords from retrieval.bm25.stopword_list removed) >= nlu.overlap.jaccard
  trigram    share of the shorter query's word 3-grams found in the other >= nlu.overlap.trigram_containment
Flagged for review (not a failure): embedding cosine (models.embedding) >= nlu.overlap.embed_cosine.
The report lists test items by id only, so no test question text is copied into reports/.

CLI: python -m nlpinv.nlu.overlap [--no-embed]     -> reports/results/intent_overlap.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

_TOK = re.compile(r"[a-z0-9]+")


def norm_tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return _TOK.findall(t)


def content(tokens: list[str], stop: set[str]) -> set[str]:
    return {t for t in tokens if t not in stop}


def trigrams(tokens: list[str]) -> set[tuple]:
    return {tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2)}


def pair_scores(a: str, b: str, stop: set[str]) -> dict:
    ta, tb = norm_tokens(a), norm_tokens(b)
    ca, cb = content(ta, stop), content(tb, stop)
    jac = len(ca & cb) / len(ca | cb) if ca | cb else 0.0
    ga, gb = trigrams(ta), trigrams(tb)
    small, big = (ga, gb) if len(ga) <= len(gb) else (gb, ga)
    tri = len(small & big) / len(small) if small else 0.0
    return {"exact": ta == tb, "jaccard": round(jac, 4), "trigram": round(tri, 4)}


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def check(queries: list[dict], refs: list[dict], stop: set[str], jaccard: float, trigram: float) -> list[dict]:
    """queries: {id, text, set}; refs: {id, text, set}. Returns failing pairs."""
    hits = []
    for q in queries:
        for r in refs:
            s = pair_scores(q["text"], r["text"], stop)
            reasons = [k for k, bad in (("exact", s["exact"]), ("jaccard", s["jaccard"] >= jaccard),
                                         ("trigram", s["trigram"] >= trigram)) if bad]
            if reasons:
                hits.append({"query_set": q["set"], "query_id": q["id"], "ref_set": r["set"], "ref_id": r["id"],
                             "reasons": reasons, **{k: s[k] for k in ("jaccard", "trigram")}})
    return hits


def embed_flags(queries: list[dict], refs: list[dict], model_name: str, threshold: float) -> list[dict]:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name)
    qa = m.encode([q["text"] for q in queries], normalize_embeddings=True, convert_to_numpy=True)
    ra = m.encode([r["text"] for r in refs], normalize_embeddings=True, convert_to_numpy=True)
    sims = qa @ ra.T
    out = []
    for i, j in zip(*((sims >= threshold).nonzero())):
        out.append({"query_set": queries[i]["set"], "query_id": queries[i]["id"], "ref_set": refs[j]["set"],
                    "ref_id": refs[j]["id"], "cosine": round(float(sims[i, j]), 4)})
    top = float(sims.max()) if sims.size else None
    return out, top


def paraphrase_vs_train_ids(res: dict) -> list[str]:
    """Paraphrase-eval ids with a lexical hit or an embedding flag against a training query."""
    ids = {h["query_id"] for h in res["eval_set_overlap"] if h["ref_set"] == "train"}
    ids |= {f["query_id"] for f in res.get("flagged_for_review", [])
            if f["query_set"] == "paraphrase_eval" and f["ref_set"] == "train"}
    return sorted(ids)


def load_sets(cfg: dict) -> tuple[list[dict], list[dict]]:
    ic = cfg["nlu"]["intent"]
    queries = [{"id": r["id"], "text": r["text"], "set": "train"} for r in read_jsonl(ic["train"])]
    queries += [{"id": r["id"], "text": r["question"], "set": "paraphrase_eval"} for r in read_jsonl(ic["paraphrase_eval"])]
    refs = [{"id": r["id"], "text": r["question"], "set": Path(p).stem}
            for p in ("eval/dev.jsonl", "eval/test.jsonl") for r in read_jsonl(p)]
    return queries, refs


def pairs_to_check(queries: list[dict], refs: list[dict]) -> list[tuple[list[dict], list[dict]]]:
    """(queries, refs) blocks: every query vs dev/test, and paraphrase-eval vs train."""
    train = [q for q in queries if q["set"] == "train"]
    para = [q for q in queries if q["set"] == "paraphrase_eval"]
    return [(queries, refs), (para, train)]


def run(cfg: dict, embed: bool = True, out_dir: str | None = "reports/results") -> dict:
    oc = cfg["nlu"]["overlap"]
    stop = {w.lower() for w in cfg["retrieval"]["bm25"]["stopword_list"]}
    queries, refs = load_sets(cfg)
    hits, maxima = [], {}
    for qs, rs in pairs_to_check(queries, refs):
        hits += check(qs, rs, stop, oc["jaccard"], oc["trigram_containment"])
        for q in qs:
            for r in rs:
                s = pair_scores(q["text"], r["text"], stop)
                m = maxima.setdefault(f'{q["set"]}_vs_{r["set"]}', {"jaccard": 0.0, "trigram": 0.0})
                m["jaccard"], m["trigram"] = max(m["jaccard"], s["jaccard"]), max(m["trigram"], s["trigram"])
    res = {"n_queries": {s: sum(q["set"] == s for q in queries) for s in ("train", "paraphrase_eval")},
           "n_refs": {s: sum(r["set"] == s for r in refs) for s in ("dev", "test")},
           "thresholds": dict(oc), "max_by_pair": maxima,
           "max_jaccard": max(m["jaccard"] for m in maxima.values()),
           "max_trigram": max(m["trigram"] for m in maxima.values()),
           "failures": [h for h in hits if h["query_set"] == "train"],
           "eval_set_overlap": [h for h in hits if h["query_set"] != "train"]}
    res["passed"] = not res["failures"]
    if embed:
        flags, tops = [], {}
        for qs, rs in pairs_to_check(queries, refs):
            f, top = embed_flags(qs, rs, cfg["models"]["embedding"], oc["embed_cosine"])
            flags += f
            tops["train_and_paraphrase_vs_dev_test" if rs is refs else "paraphrase_eval_vs_train"] = \
                round(top, 4) if top is not None else None
        res.update(embed_model=cfg["models"]["embedding"], max_cosine=tops, flagged_for_review=flags)
    if out_dir:
        p = Path(out_dir) / "intent_overlap.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--no-embed", action="store_true", help="skip the embedding-cosine review flags")
    a = ap.parse_args(argv)
    res = run(load_config(a.config), embed=not a.no_embed)
    print(json.dumps({k: v for k, v in res.items() if k not in ("failures", "eval_set_overlap", "flagged_for_review")},
                     indent=2))
    for h in res["failures"]:
        print("FAIL", h)
    for h in res["eval_set_overlap"]:
        print("REPORT", h)
    for f in res.get("flagged_for_review", []):
        print("REVIEW", f)
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
