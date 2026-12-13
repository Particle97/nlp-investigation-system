"""Adaptive retrieval router (T06, exam §4B): pick and combine retrievers by query type.

Query analysis (rules; the same label set is the baseline the T07 fine-tuned intent model must beat)
  exact       quoted phrase, a code (letters and digits mixed: "AR4", "P02") or a number that is not a 4-digit year
  temporal    a year (19xx/20xx), a temporal word (since, latest, trend ...) or a question starting with "When"
  relational  a who/which clause with a relation cue (owns/operates/develops/connected_to) or a recognised entity (whatever
              the verb: "Who is the reserve bidder for Hornsea 2"), or a relation cue within `cue_entity_max_gap` words of
              a recognised entity ("What does Orsted operate", "developed by Equinor"). A cue and an entity far apart in
              the sentence ("be developed in relation to ..., according to ENTSO-E") do not make a relation question.
  semantic    none of the above
  default     never produced by the rules; for multihop / conflict / missing questions (T07 model, T08 sub-queries)
  Precedence of the primary label: relational > exact > temporal > semantic. Every other intent whose cues fired is
  "secondary" and adds `secondary_weight` x its strategy weights. An `intent_fn` (T07) replaces the rules' primary label;
  the cues, secondaries and the year filter still come from the rules.

Strategy (config `retrieval.router.strategies`)
  weights per retriever -> weighted Reciprocal Rank Fusion (fusion.py) of each retriever's top `pool`;
  any year in the query -> filter {period: years, period_mode: router.temporal_mode} on every retriever (boost by default);
  only years that count as a period under config `dates.period` (ingest.dates.period_years, the same rules as chunk.period):
  a target/forecast year ("target for 2030", "by 2030") or a year range ("2023-2027") adds no filter/boost. The intent cue
  "a year" still counts every year;
  cap_tables -> at most `table_row_cap` CSV/JSON row chunks in the fused top-k (all strategies except exact).

Baselines, same `search` call: strategy = "bm25" | "dense" | "hybrid" (equal-weight RRF of bm25 + dense, no routing, no
year filter, no cap) | "hybrid_minmax" (the same with min-max score averaging, an ablation).

Trace: `search(..., trace=answer.trace)` appends one entry per call to `trace["retrieval"]` (intent, cues, filters, weights,
per-retriever top ids and timings), so T08 sub-queries each leave their own entry.

CLI:  python -m nlpinv.retrieval.router "Who operates Hornsea 2?" [--strategy routed] [-k 8]
      python -m nlpinv.retrieval.router --intent-eval eval/dev.jsonl     # rule intent vs the `type` field
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from ..enrich import ner
from ..ingest.dates import period_years
from ..schema import Hit
from .base import _YEAR, TABULAR, Filters, Retriever
from .fusion import cap_rows, fuse

INTENTS = ("exact", "semantic", "temporal", "relational", "default")
PRECEDENCE = ("relational", "exact", "temporal")      # semantic if none fired
BASELINES = ("bm25", "dense", "hybrid", "hybrid_minmax")
STRATEGIES = ("routed",) + BASELINES
EVAL_TYPE_TO_INTENT = {"exact": "exact", "semantic": "semantic", "temporal": "temporal", "relational": "relational",
                       "multihop": "default", "conflict": "default", "missing": "default"}

_QUOTED = re.compile(r"\"[^\"]{2,}\"|“[^”]{2,}”")
_CODE = re.compile(r"(?<![\w-])(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[A-Za-z0-9][\w-]*(?![\w-])")
_NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*(?![\w])")   # "4,885", "1.5"; never a trailing comma ("2023,")
_WORD = re.compile(r"[A-Za-z]+")
_GWORD = re.compile(r"[A-Za-z0-9]+")   # graph.link_spans word positions


@dataclass
class Plan:
    query: str
    intent: str
    intent_source: str                      # rules | model
    secondary: list[str] = field(default_factory=list)
    cues: dict = field(default_factory=dict)
    years: list[int] = field(default_factory=list)
    weights: dict = field(default_factory=dict)
    filters: dict = field(default_factory=dict)
    cap_tables: bool = True


class Router:
    def __init__(self, retrievers: dict[str, Retriever], cfg: dict, intent_fn: Callable | None = None):
        self.retrievers = retrievers
        self.cfg = cfg
        self.rc = cfg["retrieval"]["router"]
        self.period_rules = (cfg.get("dates") or {}).get("period")   # question years read like chunk periods
        self.intent_fn = intent_fn
        self.graph = retrievers.get("graph")
        rules = self.rc["rules"]
        types = set(rules["relation_types"])
        self.rel_cue = {ner.fold(w): rel for rel, ws in cfg["retrieval"]["graph"]["relation_cues"].items()
                        if rel in types for w in ws}
        self.rel_cue.update({ner.fold(w): rel for rel, ws in (rules.get("extra_relation_words") or {}).items()
                             if rel in types for w in ws})
        self.wh = {w.lower() for w in rules["wh_words"]}
        self.tw = {w.lower() for w in rules["temporal_words"]}
        self.lead = {w.lower() for w in rules["temporal_lead_words"]}
        for name in self.rc["strategies"]:
            if name not in INTENTS:
                raise ValueError(f"unknown strategy {name!r} in config; intents are {INTENTS}")
        any_r = next(iter(retrievers.values()), None)
        self.corpus = any_r.corpus if any_r is not None else None

    @classmethod
    def load(cls, cfg: dict, intent_fn: Callable | None = None, **kw) -> "Router":
        from .index import load_retrievers
        if intent_fn is None and cfg["retrieval"]["router"].get("intent_source", "rules") == "model":
            from ..nlu.intent import make_intent_fn
            intent_fn = make_intent_fn(cfg)
        return cls(load_retrievers(cfg, **kw), cfg, intent_fn)

    # ---- query analysis ----------------------------------------------------------
    def cues(self, query: str) -> dict:
        years = sorted({int(y) for y in _YEAR.findall(query)})
        numbers = [n for n in _NUMBER.findall(query) if not _YEAR.fullmatch(n)]
        codes = [c for c in _CODE.findall(query) if not _NUMBER.fullmatch(c) and not _YEAR.fullmatch(c)]
        words = [w.lower() for w in _WORD.findall(query)]
        clause_starts = {m.group(1).lower() for m in re.finditer(r"(?:^|[,;:?]\s*)([A-Za-z]+)", query.strip())}
        spans = self.graph.link_spans(query) if self.graph is not None else []
        entities = list(dict.fromkeys(n for n, _, _ in spans))
        toks = [ner.fold(x) for x in _GWORD.findall(ner.ascii_fold(query))]   # same tokens as the graph's word positions
        cue_pos = [(i, self.rel_cue[w]) for i, w in enumerate(toks) if w in self.rel_cue]
        rels = sorted({r for _, r in cue_pos})
        gap = int(self.rc["rules"]["cue_entity_max_gap"])
        near = sorted({r for i, r in cue_pos for _, s, e in spans if s - gap - 1 <= i <= e + gap})
        return {
            "quoted": _QUOTED.findall(query),
            "codes": codes,
            "numbers": numbers,
            "years": years,
            "period_years": sorted({int(y) for y in period_years(query, self.period_rules, _YEAR)}),
            "temporal_words": sorted({w for w in words if w in self.tw} | ({words[0]} & self.lead if words else set())),
            "wh": sorted(clause_starts & self.wh),
            "entities": entities,
            "relation_cues": rels,
            "relation_cues_near_entity": near,
        }

    @staticmethod
    def fired(c: dict) -> list[str]:
        out = []
        if (c["wh"] and (c["relation_cues"] or c["entities"])) or c["relation_cues_near_entity"]:
            out.append("relational")
        if c["quoted"] or c["codes"] or c["numbers"]:
            out.append("exact")
        if c["years"] or c["temporal_words"]:
            out.append("temporal")
        return out

    def classify(self, query: str) -> str:
        """Rule intent only (the T07 baseline)."""
        f = self.fired(self.cues(query))
        return f[0] if f else "semantic"

    def plan(self, query: str, intent: str | None = None, filters: dict | None = None) -> Plan:
        c = self.cues(query)
        fired = self.fired(c)
        source = "rules"
        if intent is None and self.intent_fn is not None:
            out = self.intent_fn(query)
            intent = out[0] if isinstance(out, (tuple, list)) else out
            source = "model"
        elif intent is not None:
            source = "given"
        primary = intent or (fired[0] if fired else "semantic")
        if primary not in INTENTS:
            raise ValueError(f"unknown intent {primary!r}; allowed: {INTENTS}")
        secondary = [i for i in fired if i != primary]
        strat = self.rc["strategies"]
        weights = {r: float(w) for r, w in strat[primary].items() if r != "cap_tables"}
        for s in secondary:
            for r, w in strat[s].items():
                if r != "cap_tables":
                    weights[r] = weights.get(r, 0.0) + float(self.rc["secondary_weight"]) * float(w)
        f = dict(filters or {})
        if c["period_years"] and "period" not in f:
            f.update(period=c["period_years"], period_mode=self.rc["temporal_mode"])
        Filters.parse(f)  # validate early
        return Plan(query, primary, source, secondary, c, c["period_years"], {r: round(w, 4) for r, w in weights.items()}, f,
                    bool(strat[primary].get("cap_tables", True)))

    # ---- search ----------------------------------------------------------------
    def is_table(self, chunk_id: str) -> bool:
        return self.corpus.fmts[self.corpus.id2row[chunk_id]] in TABULAR

    def search(self, query: str, k: int | None = None, strategy: str = "routed", filters: dict | None = None,
               intent: str | None = None, trace: dict | None = None) -> list[Hit]:
        k = k or self.cfg["retrieval"]["top_k"]
        rcfg = self.cfg["retrieval"]
        t0 = time.perf_counter()
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; allowed: {STRATEGIES}")
        entry: dict = {"query": query, "strategy": strategy, "k": k}
        if strategy in ("bm25", "dense"):
            out = self._run(strategy, query, k, filters, entry)
        else:
            if strategy == "routed":
                p = self.plan(query, intent, filters)
                weights, method, cap, f = p.weights, rcfg["fusion"], (int(self.rc["table_row_cap"]) if p.cap_tables else None), p.filters
                entry.update({k_: v for k_, v in asdict(p).items() if k_ != "query"})
            else:  # naive hybrid baselines: no routing, no year filter, no table cap
                weights, method, cap, f = {"bm25": 1.0, "dense": 1.0}, ("rrf" if strategy == "hybrid" else "minmax"), None, filters or {}
                entry.update(weights=weights, filters=f)
            pool = max(k, int(self.rc["pool"]))
            runs = {}
            for name, w in weights.items():
                if w > 0:
                    runs[name] = self._run(name, query, pool, f, entry)
            fused = fuse(runs, weights, method, int(rcfg["rrf_k"]))
            out, skipped = cap_rows(fused, k, self.is_table, cap)
            entry.update(fusion=method, rrf_k=int(rcfg["rrf_k"]) if method == "rrf" else None, table_row_cap=cap,
                         table_rows_skipped=skipped)
        entry["top"] = [h.chunk_id for h in out]
        entry["ms_total"] = round(1000 * (time.perf_counter() - t0), 1)
        if trace is not None:
            trace.setdefault("retrieval", []).append(entry)
        return out

    def _run(self, name: str, query: str, n: int, filters, entry: dict) -> list[Hit]:
        r = self.retrievers.get(name)
        per = entry.setdefault("retrievers", {})
        if r is None:
            per[name] = {"missing": True}
            return []
        t = time.perf_counter()
        hits = r.search(query, n, filters)
        per[name] = {"n": len(hits), "top": [h.chunk_id for h in hits[:5]], "ms": round(1000 * (time.perf_counter() - t), 1)}
        return hits


# ---- intent accuracy against the eval `type` field ------------------------------------
def intent_eval(router: Router, path: str, out_dir: str = "reports/results") -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    per, conf = [], Counter()
    for r in rows:
        gold = EVAL_TYPE_TO_INTENT[r["type"]]
        pred = router.classify(r["question"])
        c = router.cues(r["question"])
        per.append({"id": r["id"], "type": r["type"], "gold_intent": gold, "predicted": pred,
                    "fired": router.fired(c), "cues": {k: v for k, v in c.items() if v}})
        conf[(gold, pred)] += 1
    routable = [p for p in per if p["gold_intent"] != "default"]
    acc = lambda ps: round(sum(p["predicted"] == p["gold_intent"] for p in ps) / len(ps), 4) if ps else None
    labels = list(INTENTS)
    res = {
        "source": path, "n": len(per), "n_routable": len(routable),
        "accuracy_routable": acc(routable),
        "accuracy_all": acc(per),
        "note": "rules never predict `default` (multihop/conflict/missing), so accuracy_all counts those as errors; "
                "accuracy_routable is over exact/semantic/temporal/relational gold types only. Rules are hand-written, "
                "not fitted; weights and rules frozen before any eval/test.jsonl result.",
        "confusion": {g: {p: conf[(g, p)] for p in labels if conf[(g, p)]} for g in labels if any(conf[(g, p)] for p in labels)},
        "per_query": per,
    }
    out = Path(out_dir) / f"router_intent_{Path(path).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    res["written_to"] = str(out)
    return res


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description="Adaptive retrieval router: print the routing trace and hits")
    ap.add_argument("query", nargs="?")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--strategy", choices=STRATEGIES, default="routed")
    ap.add_argument("--intent", choices=INTENTS, help="force the primary intent")
    ap.add_argument("-k", type=int)
    ap.add_argument("--intent-eval", metavar="JSONL", help="score rule intents against the `type` field (no index search)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    cfg = load_config(a.config)
    if a.intent_eval:
        from .index import load_retrievers
        router = Router(load_retrievers(cfg, names=("graph",)), cfg)   # the graph is only needed to link entities
        res = intent_eval(router, a.intent_eval)
        print(json.dumps({k: v for k, v in res.items() if k != "per_query"}, indent=2))
        for p in res["per_query"]:
            print(f'{p["id"]:5} {p["type"]:10} gold={p["gold_intent"]:10} pred={p["predicted"]:10} fired={p["fired"]}')
        return
    if not a.query:
        ap.error("give a query or --intent-eval")
    router = Router.load(cfg)
    trace: dict = {}
    hits = router.search(a.query, a.k, a.strategy, intent=a.intent, trace=trace)
    print(json.dumps(trace["retrieval"][0], indent=2, ensure_ascii=False))
    c = router.corpus
    for i, h in enumerate(hits, 1):
        text = c.texts[c.id2row[h.chunk_id]].replace("\n", " ")
        print(f"{i:2}. {h.chunk_id:12} {h.score:.4f}  {text[:150]}")


if __name__ == "__main__":
    main()
