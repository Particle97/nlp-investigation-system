"""Routed retrieval vs baselines on DEV queries only: `python -m nlpinv.retrieval.experiments --out <json>`.

For every answerable query of eval/dev.jsonl, runs strategies bm25, dense, hybrid, hybrid_minmax and routed (top 8) and
scores them against gold chunks from eval.gold: Recall@5, Recall@8, MRR@8, doc-level Recall@8, overall and per `type`.
Latency per strategy: the first query (warm-up: model load / caches) is reported apart from the mean of the others.
Also records the rule intent accuracy on all dev queries and the router config used. eval/test.jsonl is refused.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from pathlib import Path
from statistics import mean

from ..eval.gold import GoldMapper
from ..eval.metrics import aggregate, query_metrics
from .router import EVAL_TYPE_TO_INTENT, STRATEGIES, Router

DEV = "eval/dev.jsonl"
K = 8
ORDER = ("bm25", "dense", "hybrid", "hybrid_minmax", "routed")


def refuse_test(path: str) -> None:
    if Path(path).name == "test.jsonl" or "test" in Path(path).stem:
        raise ValueError("eval/test.jsonl is test-only: this experiment runs on dev queries only")


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def run(router: Router, cfg: dict, dev_path: str = DEV, strategies=ORDER) -> dict:
    refuse_test(dev_path)
    assert set(strategies) <= set(STRATEGIES)
    rows = [json.loads(l) for l in open(dev_path, encoding="utf-8") if l.strip()]
    t0 = time.time()
    mapper = GoldMapper.from_corpus(router.corpus)
    gold = {r["id"]: mapper.map_query(r) for r in rows if r.get("answerable", True)}
    gold_s = round(time.time() - t0, 1)
    qs = [r for r in rows if r["id"] in gold]
    res: dict = {"source": dev_path, "k": K, "git": _git_rev(), "n_queries": len(qs),
                 "excluded_unanswerable": [r["id"] for r in rows if r["id"] not in gold],
                 "router_config": cfg["retrieval"]["router"], "fusion": cfg["retrieval"]["fusion"],
                 "rrf_k": cfg["retrieval"]["rrf_k"], "index_type": cfg["retrieval"]["index_type"],
                 "gold_mapping_s": gold_s,
                 "gold": {qid: {"gold_docs": g["gold_docs"], "unmatched": g["unmatched"],
                                "items": [{k: it[k] for k in ("item", "in_doc", "span", "elsewhere")} for it in g["items"]]}
                          for qid, g in gold.items()},
                 "unmatched_items": {qid: g["unmatched"] for qid, g in gold.items() if g["unmatched"]},
                 "strategies": {}}
    for s in strategies:
        per, times = [], []
        for r in qs:
            g = gold[r["id"]]
            items = [set(it["gold"]) for it in g["items"]]
            trace: dict = {}
            t1 = time.perf_counter()
            hits = router.search(r["question"], K, strategy=s, trace=trace)
            times.append(1000 * (time.perf_counter() - t1))
            ranked = [h.chunk_id for h in hits]
            row = {"id": r["id"], "type": r["type"], "top": ranked,
                   "metrics": query_metrics(ranked, items, set(g["gold_docs"]))}
            if s == "routed":
                e = trace["retrieval"][0]
                row.update(intent=e["intent"], secondary=e["secondary"], weights=e["weights"], filters=e["filters"])
            per.append(row)
        agg = aggregate(per)
        agg["latency_ms"] = {"first_query": round(times[0], 1), "mean_rest": round(mean(times[1:]), 1) if len(times) > 1 else None}
        agg["per_query"] = per
        res["strategies"][s] = agg
    preds = [(EVAL_TYPE_TO_INTENT[r["type"]], router.classify(r["question"])) for r in rows]
    routable = [(g, p) for g, p in preds if g != "default"]
    res["intent_accuracy"] = {"routable": round(sum(g == p for g, p in routable) / len(routable), 4),
                              "n_routable": len(routable), "all": round(sum(g == p for g, p in preds) / len(preds), 4),
                              "n_all": len(preds)}
    return res


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dev", default=DEV)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    refuse_test(a.dev)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    cfg = load_config(a.config)
    res = run(Router.load(cfg), cfg, a.dev)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"unmatched evidence items: {res['unmatched_items'] or 'none'}")
    print(f"intent accuracy: {res['intent_accuracy']}")
    print(f"{'strategy':14} {'R@5':>6} {'R@8':>6} {'MRR@8':>6} {'docR@8':>6} {'first ms':>9} {'mean ms':>8}")
    for s, v in res["strategies"].items():
        o = v["overall"]
        print(f"{s:14} {o['recall@5']:6.3f} {o['recall@8']:6.3f} {o['mrr@8']:6.3f} {o['doc_recall@8']:6.3f} "
              f"{v['latency_ms']['first_query']:9.1f} {v['latency_ms']['mean_rest']:8.1f}")


if __name__ == "__main__":
    main()
