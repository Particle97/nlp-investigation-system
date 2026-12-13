"""Single-shot vs multi-hop retrieval on DEV queries only (T08, exam §4D).

    python -m nlpinv.reasoning.experiments --out reports/results/multihop_dev.json   (also writes the .md next to it)

Strategies, all with the same budget of K=8 chunks:
  single_routed   Router.search(question) (= hop 0 of every multi-hop run)
  single_hybrid   equal-weight RRF of BM25 + dense, no routing
  mh_rules        multi-hop, rule decomposition, round-robin merge, single-shot fallback
  mh_llm          multi-hop, models.llm (Qwen2.5-1.5B-Instruct) decomposition (rules if its output does not parse)
  mh_llm_small    multi-hop, models.llm_small (Qwen2.5-0.5B-Instruct)
Ablations computed from the SAME hops (no new retrieval): weighted RRF merge across hops, the merge without the fallback,
and per-hop: the merge without hop h (which evidence each hop contributed).
Metrics (eval.gold + eval.metrics): Recall@5/8, MRR@8, doc Recall@8, gold docs found (distinct docs of retrieved gold
chunks; >=2 is the §4D criterion for queries citing >=2 docs), the hop that found each gold item, the single-passage
heuristic, latency (first query = model loads, reported apart). Dev is tiny (3 queries need 2 docs): per-query results,
no claims about trends. eval/test.jsonl is refused (T11 adds a deliberate --final-test later).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from statistics import mean

from ..eval.gold import GoldMapper
from ..eval.metrics import aggregate, query_metrics
from ..retrieval.experiments import _git_rev, refuse_test
from .multihop import MultiHop, default_intent_fn, interleave, merged_or_fallback

DEV = "eval/dev.jsonl"
K = 8
HIGHLIGHT = ("d012", "d013", "d014")
METRICS = ("recall@5", "recall@8", "mrr@8", "doc_recall@8")


def gold_docs_found(ranked: list[str], items: list[set[str]]) -> list[str]:
    gold = set().union(*items) if items else set()
    return sorted({c.split("#")[0] for c in ranked if c in gold})


def score(ranked: list[str], g: dict) -> dict:
    items = [set(it["gold"]) for it in g["items"]]
    m = query_metrics(ranked, items, set(g["gold_docs"]))
    found = gold_docs_found(ranked, items)
    m["gold_docs_found"] = len(found)
    m["ge2_gold_docs"] = float(len(found) >= 2)
    return m


def items_by_hop(g: dict, ranked: list[str], prov: dict) -> list[dict]:
    out = []
    for it in g["items"]:
        hit = [c for c in ranked if c in set(it["gold"])]
        out.append({"item": it["item"][:90], "retrieved": hit,
                    "hops": sorted({p["hop"] for c in hit for p in prov.get(c, [])})})
    return out


def run_mh(mh: MultiHop, qs: list[dict], gold: dict, decomposer: str, cfg: dict) -> dict:
    per, times, dec_ms = [], [], []
    for r in qs:
        g = gold[r["id"]]
        trace: dict = {}
        t = time.perf_counter()
        res = mh.run(r["question"], K, decomposer, "interleave", trace=trace)
        times.append(1000 * (time.perf_counter() - t))
        dec_ms.append(res.timings["decompose_ms"])
        ranked = res.evidence
        hops = res.hops
        abl = {}
        if len(hops) > 1:
            nofb = [h.chunk_id for h in interleave([h.hits for h in hops], K)]
            rrf_ids = [h.chunk_id for h in merged_or_fallback(hops, K, "rrf", cfg, cfg["multihop"]["fallback_new_docs"])[0]]
            abl = {"no_fallback": {"top": nofb, "metrics": score(nofb, g)},
                   "rrf": {"top": rrf_ids, "metrics": score(rrf_ids, g)},
                   "drop_hop": {}}
            for h in hops:
                ids = [x.chunk_id for x in interleave([o.hits for o in hops if o.hop != h.hop], K)]
                abl["drop_hop"][str(h.hop)] = {"query": h.query, "top": ids, "metrics": score(ids, g)}
        per.append({
            "id": r["id"], "type": r["type"], "top": ranked, "metrics": score(ranked, g),
            "detected": res.detected, "reasons": res.reasons, "decomposer": res.decomposer, "llm_output": res.llm_output,
            "sub_questions": [{"text": s.text, "kind": s.kind, "query": s.query, "bridge": s.bridge} for s in res.sub_questions],
            "fallback": res.fallback, "hops": [{"hop": h.hop, "query": h.query, "top": [x.chunk_id for x in h.hits]} for h in hops],
            "provenance": res.provenance, "gold_items": items_by_hop(g, ranked, res.provenance),
            "single_passage": res.single_passage, "evidence_table": res.table, "timings": res.timings,
            "ablations": abl})
    return _finish(per, times) | {"decompose_ms_mean": round(mean(dec_ms), 1)}


def run_single(router, qs, gold, strategy: str) -> dict:
    per, times = [], []
    for r in qs:
        t = time.perf_counter()
        hits = router.search(r["question"], K, strategy=strategy)
        times.append(1000 * (time.perf_counter() - t))
        ranked = [h.chunk_id for h in hits]
        per.append({"id": r["id"], "type": r["type"], "top": ranked, "metrics": score(ranked, gold[r["id"]])})
    return _finish(per, times)


def _finish(per: list[dict], times: list[float]) -> dict:
    agg = aggregate(per)
    agg["latency_ms"] = {"first_query": round(times[0], 1),
                         "mean_rest": round(mean(times[1:]), 1) if len(times) > 1 else None}
    agg["per_query"] = per
    return agg


def run(cfg: dict, dev_path: str = DEV, llms: tuple[str, ...] | None = None) -> dict:
    from .. import models
    from ..retrieval.router import Router
    refuse_test(dev_path)
    rows = [json.loads(l) for l in open(dev_path, encoding="utf-8") if l.strip()]
    router = Router.load(cfg)
    mapper = GoldMapper.from_corpus(router.corpus)
    gold = {r["id"]: mapper.map_query(r) for r in rows if r.get("answerable", True)}
    qs = [r for r in rows if r["id"] in gold]
    intent_fn = default_intent_fn(cfg)
    llms = llms or (cfg["models"]["llm"], cfg["models"]["llm_small"])
    res = {"source": dev_path, "k": K, "git": _git_rev(), "n_queries": len(qs), "highlight": list(HIGHLIGHT),
           "excluded_unanswerable": [r["id"] for r in rows if r["id"] not in gold],
           "multihop_config": cfg["multihop"], "router_intent_source": cfg["retrieval"]["router"]["intent_source"],
           "detection_intent_model": intent_fn is not None, "llms": list(llms),
           "unmatched_items": {q: g["unmatched"] for q, g in gold.items() if g["unmatched"]},
           "gold": {q: {"gold_docs": g["gold_docs"], "items": [{"item": it["item"], "gold": it["gold"]} for it in g["items"]]}
                    for q, g in gold.items()},
           "strategies": {}}
    S = res["strategies"]
    S["single_routed"] = run_single(router, qs, gold, "routed")
    S["single_hybrid"] = run_single(router, qs, gold, "hybrid")
    S["mh_rules"] = run_mh(MultiHop(router, cfg, intent_fn=intent_fn), qs, gold, "rules", cfg)
    for name, key in zip(llms, ("mh_llm", "mh_llm_small")):
        S[key] = run_mh(MultiHop(router, cfg, intent_fn=intent_fn, llm_name=name), qs, gold, "llm", cfg)
        S[key]["llm"] = name
        models.release_llm()
    return res


# ---- markdown ----------------------------------------------------------------------------------
def _f(x):
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def markdown(res: dict) -> str:
    S = res["strategies"]
    names = list(S)
    mhs = [s for s in names if s.startswith("mh_")]
    gd = {q: len(v["gold_docs"]) for q, v in res["gold"].items()}
    L = [f"# Single-shot vs multi-hop retrieval on dev (T08)", "",
         f"Source `{res['source']}`, {res['n_queries']} answerable queries, k={res['k']} chunks for every strategy, git "
         f"{res['git']} + working tree. Generated by `python -m nlpinv.reasoning.experiments`. Detection: T07 intent model "
         f"{'on' if res['detection_intent_model'] else 'off'} + rule cues. LLMs: {', '.join(res['llms'])} (greedy).",
         "", "**Dev is tiny:** only d012, d013 (multihop) and d014 (conflict) cite 2 docs. Results are per query; "
         "means are shown for completeness, not as evidence of a trend. Bridge resolution is demonstrated (tests, CLI "
         "demo), not evaluated: no dev query needs a bridge entity.", "",
         "## Per query: Recall@8 / gold docs found (of cited)", "",
         "| query | type | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    pq = {s: {r["id"]: r for r in S[s]["per_query"]} for s in names}
    for q in pq["single_routed"]:
        star = "**" if q in res["highlight"] else ""
        cells = []
        for s in names:
            r = pq[s][q]
            fb = r.get("fallback")
            tag = "" if not s.startswith("mh_") else (" (single)" if fb else " (mh)")
            cells.append(f"{r['metrics']['recall@8']:.2f} / {r['metrics']['gold_docs_found']}of{gd[q]}{tag}")
        L.append(f"| {star}{q}{star} | {pq['single_routed'][q]['type']} | " + " | ".join(cells) + " |")
    L += ["", "(mh) = multi-hop merge used; (single) = fell back to hop 0 (not detected / no decomposition / no new doc).", "",
          "## Means (all 14; and the 3 queries citing 2 docs)", "",
          "| strategy | R@5 | R@8 | MRR@8 | docR@8 | R@8 on d012-d014 | >=2 gold docs on d012-d014 | latency first / mean-rest ms | decompose ms (mean) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in names:
        o = S[s]["overall"]
        hl = [pq[s][q] for q in res["highlight"] if q in pq[s]]
        lat = S[s]["latency_ms"]
        L.append(f"| {s} | " + " | ".join(_f(o[m]) for m in METRICS)
                 + f" | {mean(r['metrics']['recall@8'] for r in hl):.3f} | {sum(r['metrics']['ge2_gold_docs'] for r in hl):.0f}/{len(hl)}"
                 + f" | {lat['first_query']} / {lat['mean_rest']} | {_f(S[s].get('decompose_ms_mean'))} |")
    L += ["", "## Detection and generated sub-questions", ""]
    for q in pq["single_routed"]:
        r0 = pq[mhs[0]][q]
        if not r0["detected"]:
            continue
        L.append(f"### {q} ({r0['type']}) — detected by {', '.join(r0['reasons'])}")
        for s in mhs:
            r = pq[s][q]
            subs = "; ".join(f"`{x['query'] or x['text']}`" for x in r["sub_questions"]) or "(none)"
            raw = f" — raw LLM output: `{(r['llm_output'] or '').replace('`', '')[:160]}`" if r["llm_output"] is not None and \
                (r["decomposer"].endswith("->rules") or not r["sub_questions"]) else ""
            L.append(f"- **{s}** [{r['decomposer']}] fallback={r['fallback']}: {subs}{raw}")
        L.append("")
    L += ["## Per-hop ablation (merge without hop h; no fallback, same hops)", "",
          "| query | strategy | hop | query searched | R@8 | gold docs | R@8 without this hop | gold docs without |",
          "|---|---|---|---|---|---|---|---|"]
    for q in pq["single_routed"]:
        for s in mhs:
            r = pq[s][q]
            a = r["ablations"]
            if not a:
                continue
            full = a["no_fallback"]["metrics"]
            for h in r["hops"]:
                d = a["drop_hop"][str(h["hop"])]["metrics"]
                L.append(f"| {q} | {s} | {h['hop']} | {h['query'][:70]} | {full['recall@8']:.2f} | {full['gold_docs_found']} | "
                         f"{d['recall@8']:.2f} | {d['gold_docs_found']} |")
    L += ["", "## Merge ablation: round-robin (main) vs weighted RRF across hops vs no fallback (Recall@8)", "",
          "| query | strategy | interleave + fallback | rrf + fallback | interleave, no fallback |", "|---|---|---|---|---|"]
    for q in pq["single_routed"]:
        for s in mhs:
            r = pq[s][q]
            if r["ablations"]:
                a = r["ablations"]
                L.append(f"| {q} | {s} | {r['metrics']['recall@8']:.2f} | {a['rrf']['metrics']['recall@8']:.2f} | "
                         f"{a['no_fallback']['metrics']['recall@8']:.2f} |")
    L += ["", "## Highlighted queries: which hop found each gold item; single-passage check (heuristic)", "",
          "Heuristic: a chunk covers a sub-question if one sentence holds its key entity (highest-idf linked entity), "
          "its year (if any) and a number (T04 entities, no LLM). \"needs combined\" = every sub-question is covered by "
          "some retrieved chunk and no single retrieved chunk covers all of them.", ""]
    for q in res["highlight"]:
        for s in mhs:
            r = pq[s][q]
            L.append(f"**{q} / {s}** (fallback={r['fallback']})")
            for it in r["gold_items"]:
                L.append(f"- gold `{it['item']}` -> retrieved {it['retrieved'] or 'no'} via hops {it['hops'] or '-'}")
            sp = r["single_passage"] or {}
            L.append(f"- single chunk covers all: {sp.get('single_chunk_covers_all')} {sp.get('covering_single_chunks') or ''}; "
                     f"all sub-questions covered: {sp.get('all_sub_questions_covered')}; needs combined evidence: "
                     f"{sp.get('needs_combined_evidence')}")
            for row in r["evidence_table"] or []:
                cov = [c for c in row["chunks"] if c["covers"]]
                if cov:
                    c = cov[0]
                    vals = ", ".join(v["text"] for v in c["values"])
                    L.append(f"  - hop {row['hop']} `{row['sub_question'][:70]}` key={row['key_entity']} -> "
                             f"{c['chunk_id']}: \"{(c['sentence'] or '')[:160]}\" [{vals}]")
                else:
                    L.append(f"  - hop {row['hop']} `{row['sub_question'][:70]}` key={row['key_entity']} -> no covering chunk")
            L.append("")
    L += [f"Evidence items matching no chunk (misses for every strategy): {res['unmatched_items'] or 'none'}. "
          "Known data limits: chunk.period ignores year ranges and target/forecast years since the T03 period fix (H06#1 / H07#1 "
          "are now 2022 / 2023), so a query year that is a target year (\"target for 2030\") no longer boosts target chunks."]
    return "\n".join(L) + "\n"


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dev", default=DEV)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md-only", action="store_true", help="rewrite the .md from an existing --out JSON")
    a = ap.parse_args(argv)
    refuse_test(a.dev)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    out = Path(a.out)
    if a.md_only:
        res = json.loads(out.read_text(encoding="utf-8"))
    else:
        res = run(load_config(a.config), a.dev)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    out.with_suffix(".md").write_text(markdown(res), encoding="utf-8")
    print(f"wrote {out} and {out.with_suffix('.md')}")
    for s, v in res["strategies"].items():
        o = v["overall"]
        print(f"{s:14} R@8 {o['recall@8']:.3f} docR@8 {o['doc_recall@8']:.3f} latency {v['latency_ms']}")


if __name__ == "__main__":
    main()
