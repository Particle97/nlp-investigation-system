"""T11 end-to-end evaluation: retrieval metrics, answer metrics, baselines, ablations, runtime.

  python -m nlpinv.eval.run_eval                         DEV (eval/dev.jsonl), every system, 1.5B
  python -m nlpinv.eval.run_eval --llm small             DEV, 0.5B
  python -m nlpinv.eval.run_eval --systems full --set generation.max_context_tokens=1024 --tag ctx1024
                                                         DEV experiment (§G): config override, output suffixed by the tag
  python -m nlpinv.eval.run_eval --freeze                write reports/results/final_freeze.json (hash of config + code + store)
  python -m nlpinv.eval.run_eval --final-test            TEST (eval/test.jsonl), ONCE: refuses unless the freeze hash matches
                                                         and refuses if test results already exist; no --set / --tag allowed

Retrieval (answerable queries, gold chunks from eval.gold): strategies bm25, dense, hybrid (RRF, no routing), routed (T06),
hybrid_multihop and routed_multihop (T08; = the full system's evidence). Recall@k, MRR@k, nDCG@k for k in 3/5/8/10,
doc-level Recall@8, mean latency.
Answers (one pipeline run per query at the configured coverage threshold, no forced retry = the deployed behaviour):
  full          routed retrieval + multi-hop + verifier (the system)
  bm25_rag      BM25-only retrieval, single shot, same generator + verifier        (baseline)
  dense_rag     dense-only retrieval, single shot, same generator + verifier       (baseline)
  no_router     fixed hybrid weights (bm25 1 + dense 1, RRF, no year filter / table cap) + multi-hop + verifier   (ablation)
  no_multihop   routed single shot + verifier                                      (ablation)
  no_verifier   routed + multi-hop; every cited generated line is accepted as a supported fact (no NLI / numeric /
                grounding check); coverage and abstention still computed on those lines                       (ablation)
Answer metrics: abstention (balanced accuracy, abstain recall, false-abstention rate) over all queries; on answerable
queries token precision / recall / F1 and exact match of the answer text (supported facts + inferences, joined) against
the reference answer (abstained = empty answer, scores 0), gold-figure recall (T10 parser), citation precision at chunk level
(cited chunk is a gold chunk of the query) and doc level (cited chunk is from a gold doc). Bootstrap 95% CIs over queries.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import statistics as st
import string
import time
from collections import Counter
from pathlib import Path

import numpy as np

R = Path("reports/results")
DEV = Path("eval/dev.jsonl")
TEST = Path("eval/test.jsonl")
FREEZE = R / "final_freeze.json"
KS = (3, 5, 8, 10)
RET_STRATEGIES = ("bm25", "dense", "hybrid", "routed", "hybrid_multihop", "routed_multihop")
SYSTEMS = {  # name: (retrieval strategy, multi-hop, verifier)
    "full": ("routed", True, True),
    "bm25_rag": ("bm25", False, True),
    "dense_rag": ("dense", False, True),
    "no_router": ("hybrid", True, True),
    "no_multihop": ("routed", False, True),
    "no_verifier": ("routed", True, False),
}


# ---- queries -------------------------------------------------------------------------------------------
def load_queries(split: str, _final_test: bool = False) -> list[dict]:
    """dev only, unless called from the frozen --final-test path."""
    if split == "dev":
        path = DEV
    elif split == "test" and _final_test:
        path = TEST
    else:
        raise SystemExit("eval/test.jsonl is read only by `run_eval --final-test` (frozen config)")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---- retrieval metrics ----------------------------------------------------------------------------------
def ndcg_at(ranked: list[str], items: list[set[str]], k: int) -> float:
    """Item-level nDCG: a ranked chunk gains 1 if it covers an evidence item not covered higher up (copies of one quote
    count once); ideal = one new item per rank for min(#items, k) ranks."""
    if not items:
        return 0.0
    done, dcg = set(), 0.0
    for r, c in enumerate(ranked[:k], start=1):
        new = [i for i, g in enumerate(items) if i not in done and c in g]
        if new:
            done.add(new[0])
            dcg += 1.0 / math.log2(r + 1)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(items), k) + 1))
    return dcg / ideal


def ret_metrics(ranked: list[str], items: list[set[str]], gold_docs: set[str], ks=KS) -> dict:
    from .metrics import doc_recall_at, mrr_at, recall_at
    m = {}
    for k in ks:
        m[f"recall@{k}"] = recall_at(ranked, items, k)
        m[f"mrr@{k}"] = mrr_at(ranked, items, k)
        m[f"ndcg@{k}"] = ndcg_at(ranked, items, k)
    m["doc_recall@8"] = doc_recall_at(ranked, gold_docs, 8)
    return m


class StrategyRouter:
    """The T06 router with its strategy fixed (baselines / no-router ablation). Everything else is delegated."""
    def __init__(self, router, strategy: str):
        self._r, self._s = router, strategy

    def search(self, query, k=None, strategy="routed", filters=None, intent=None, trace=None):
        return self._r.search(query, k, self._s, filters, intent, trace)

    def __getattr__(self, name):
        return getattr(self._r, name)


def make_multihop(router, cfg: dict, strategy: str, multihop: bool, llm_name: str):
    from ..reasoning.multihop import MultiHop, default_intent_fn
    r = router if strategy == "routed" else StrategyRouter(router, strategy)
    mh = MultiHop(r, cfg, intent_fn=default_intent_fn(cfg) if multihop else None, llm_name=llm_name)
    if not multihop:
        mh.rules.cues = lambda q: []        # never detected -> hop 0 only (single shot)
    return mh


def gold_for(corpus, queries: list[dict]) -> dict:
    from .gold import GoldMapper
    mapper = GoldMapper.from_corpus(corpus)
    return {q["id"]: mapper.map_query(q) for q in queries if q.get("answerable", True)}


def retrieval_eval(router, queries: list[dict], strategies=RET_STRATEGIES, ks=KS, cfg: dict | None = None,
                   llm_name: str | None = None) -> dict:
    """Per strategy: mean metrics overall and by type, latency, per-query top lists. Single-shot strategies are run once at
    max(ks) (their top-k is a prefix of the top-max); multi-hop strategies are run at every k (the merge depends on k)."""
    from .metrics import aggregate
    cfg = cfg or router.cfg
    gold = gold_for(router.corpus, queries)
    qs = [q for q in queries if q["id"] in gold]
    out = {"n_queries": len(qs), "ks": list(ks), "unmatched_items": {i: g["unmatched"] for i, g in gold.items() if g["unmatched"]},
           "strategies": {}}
    kmax = max(ks)
    for s in strategies:
        base, _, mh = s.partition("_")
        per, times = [], []
        m = make_multihop(router, cfg, base, True, llm_name or cfg["models"]["llm"]) if mh else None
        for q in qs:
            g = gold[q["id"]]
            items = [set(it["gold"]) for it in g["items"]]
            gd = set(g["gold_docs"])
            if m is None:
                t = time.perf_counter()
                ranked = [h.chunk_id for h in router.search(q["question"], kmax, strategy=base)]
                times.append(1000 * (time.perf_counter() - t))
                met = ret_metrics(ranked, items, gd, ks)
                tops = {kmax: ranked}
            else:
                met, tops = {}, {}
                for k in ks:
                    t = time.perf_counter()
                    ranked = m.run(q["question"], k=k, evidence_table=False).evidence
                    if k == 8:
                        times.append(1000 * (time.perf_counter() - t))
                    mk = ret_metrics(ranked, items, gd, ks)
                    met.update({x: v for x, v in mk.items() if x.endswith(f"@{k}")})
                    tops[k] = ranked
                met["doc_recall@8"] = ret_metrics(tops[8], items, gd, ks)["doc_recall@8"] if 8 in tops else None
            per.append({"id": q["id"], "type": q["type"], "metrics": met, "top": tops})
        agg = aggregate(per)
        agg["latency_ms"] = {"first_query": round(times[0], 1),
                             "mean_rest": round(st.mean(times[1:]), 1) if len(times) > 1 else None,
                             "p50": round(float(np.percentile(times, 50)), 1), "p95": round(float(np.percentile(times, 95)), 1)}
        agg["per_query"] = per
        out["strategies"][s] = agg
    return out


# ---- answer metrics --------------------------------------------------------------------------------------
def _norm_tokens(s: str) -> list[str]:
    s = s.lower()
    s = "".join(ch if ch not in string.punctuation or ch in ".," else " " for ch in s)
    s = re.sub(r"(?<!\d)[.,]|[.,](?!\d)", " ", s)          # keep 4,885 and 1.3 together, drop sentence punctuation
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return s.split()


def token_prf(pred: str, ref: str) -> tuple[float, float, float]:
    p, r = _norm_tokens(pred), _norm_tokens(ref)
    if not p or not r:
        return 0.0, 0.0, 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0, 0.0, 0.0
    prec, rec = common / len(p), common / len(r)
    return prec, rec, 2 * prec * rec / (prec + rec)


def answer_metrics(rec: dict, q: dict, gold: dict | None, cfg: dict) -> dict:
    from .generation_eval import gold_number_recall
    texts = [t for t, _ in rec["facts"]] + [t for t, _ in rec["inferences"]]
    text = " ".join(texts) if not rec["abstained"] else ""
    m = {"abstained": rec["abstained"], "answerable": q["answerable"]}
    if not q["answerable"]:
        return m
    p, r, f = token_prf(text, q["answer"])
    m.update(token_p=p, token_r=r, token_f1=f,
             em=float(bool(text) and _norm_tokens(text) == _norm_tokens(q["answer"])))
    got, tot = gold_number_recall(q["answer"], [text] if text else [], cfg)
    m.update(fig_got=got, fig_tot=tot)
    cites = [s for _, srcs in rec["facts"] for s in srcs] if not rec["abstained"] else []
    gchunks = set().union(*[set(it["gold"]) for it in gold["items"]]) if gold and gold["items"] else set()
    gdocs = (set(gold["gold_docs"]) if gold else set()) | {c.split("#")[0] for c in gchunks}   # incl. docs holding a copy
    m.update(n_cites=len(cites), cites_gold_chunk=sum(c in gchunks for c in cites),
             cites_gold_doc=sum(c.split("#")[0] in gdocs for c in cites))
    return m


def summarise_answers(rows: list[dict], n_boot: int, seed: int) -> dict:
    def stats(rs: list[dict]) -> dict:
        y = [not r["answerable"] for r in rs]
        p = [r["abstained"] for r in rs]
        tp = sum(a and b for a, b in zip(y, p)); fp = sum(b and not a for a, b in zip(y, p))
        fn = sum(a and not b for a, b in zip(y, p)); tn = sum(not a and not b for a, b in zip(y, p))
        rec_ = tp / (tp + fn) if tp + fn else float("nan")
        spec = tn / (tn + fp) if tn + fp else float("nan")
        ans = [r for r in rs if r["answerable"]]
        answered = [r for r in ans if not r["abstained"]]
        ft = sum(r["fig_tot"] for r in ans)
        fa = sum(r["fig_tot"] for r in answered)
        nc = sum(r["n_cites"] for r in ans)
        mean = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
        return {
            "n": len(rs), "answerable": len(ans), "answered_answerable": len(answered),
            "unanswerable_answered": fn,
            "abstain_balanced_accuracy": (rec_ + spec) / 2, "abstain_recall": rec_, "false_abstention_rate": fp / (fp + tn) if fp + tn else float("nan"),
            "token_f1": mean([r["token_f1"] for r in ans]), "token_recall": mean([r["token_r"] for r in ans]),
            "token_precision_answered": mean([r["token_p"] for r in answered]),
            "token_f1_answered": mean([r["token_f1"] for r in answered]),
            "exact_match": mean([r["em"] for r in ans]),
            "gold_figure_recall": sum(r["fig_got"] for r in ans) / ft if ft else float("nan"),
            "gold_figure_recall_answered": sum(r["fig_got"] for r in answered) / fa if fa else float("nan"),
            "citation_precision_chunk": sum(r["cites_gold_chunk"] for r in ans) / nc if nc else float("nan"),
            "citation_precision_doc": sum(r["cites_gold_doc"] for r in ans) / nc if nc else float("nan"),
            "citations": nc,
        }
    point = stats(rows)
    rng = np.random.default_rng(seed)
    keys = ("abstain_balanced_accuracy", "token_f1", "gold_figure_recall", "citation_precision_chunk", "citation_precision_doc")
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        s = stats([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        for k in keys:
            if not math.isnan(s[k]):
                samples[k].append(s[k])
    point["ci95"] = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if v else None
                     for k, v in samples.items()}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in point.items()}


def latency(rows: list[dict]) -> dict:
    out = {}
    for key in ("retrieve_ms", "r1_generate_ms", "r1_verify_ms", "contradictions_ms", "total_ms"):
        xs = [r["timings"][key] for r in rows if r["timings"].get(key) is not None]
        if xs:
            out[key] = {"p50": round(float(np.percentile(xs, 50)), 1), "p90": round(float(np.percentile(xs, 90)), 1),
                        "p95": round(float(np.percentile(xs, 95)), 1), "max": round(max(xs), 1)}
    out["retry_rounds"] = sum("r2_generate_ms" in r["timings"] for r in rows)
    gen = [g for r in rows for g in r["llm_calls"]]
    out["tokens_per_s_median"] = round(st.median([g["new_tokens"] / g["seconds"] for g in gen if g.get("seconds")]), 1) if gen else None
    out["prompt_tokens_median"] = st.median([g["prompt_tokens"] for g in gen]) if gen else None
    out["evidence_chunks_shown_median"] = st.median([r["n_shown"] for r in rows])
    out["gpu_peak_mb_max"] = max((r["gpu_peak_mb"] or 0) for r in rows)
    return out


# ---- the answer runs ---------------------------------------------------------------------------------------
class AcceptAll:
    """no_verifier ablation: every cited generated line is labelled supported (no NLI / numeric / grounding)."""
    def verify_batch(self, items, v=None):
        from ..reasoning.verify import Verdict
        f = {"entail_norm": 1.0, "contra_norm": 0.0, "numbers": {"items": [], "mismatched": [], "absent": []},
             "grounding": {"missing": []}}
        return [Verdict("supported", dict(f), "accept_all") for _ in items]

    def is_inference(self, f, th=None):
        return False


def run_answers(cfg: dict, queries: list[dict], systems: list[str], llm_key: str, out_jsonl: Path) -> list[dict]:
    import torch
    from .. import models
    from ..reasoning.answer import Pipeline
    name = cfg["models"][llm_key]
    base = Pipeline.load(cfg, name)
    router = base.router
    gold = gold_for(router.corpus, queries)
    rows = []
    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for sysname in systems:
            strat, mh, ver = SYSTEMS[sysname]
            pipe = Pipeline(cfg, make_multihop(router, cfg, strat, mh, name), name, gen_fn=base.gen_fn,
                            count_tokens=base.count_tokens, verifier=base.verifier if ver else AcceptAll(),
                            contradictions=base.contra, df=base.df)
            for q in queries:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                a = pipe.answer(q["question"])
                rounds = a.trace["generation"]["rounds"]
                rec = {"system": sysname, "llm": llm_key, "id": q["id"], "type": q["type"], "answerable": q["answerable"],
                       "abstained": bool(a.abstained),
                       "facts": [(c.text, c.sources) for c in a.supported_facts],
                       "inferences": [(c.text, c.sources) for c in a.inferences],
                       "missing": a.missing_information, "conflicts": len(a.conflicting_evidence),
                       "coverage": a.trace["verification"]["coverage"]["score"],
                       "labels": a.trace["verification"]["labels"],
                       "evidence_ids": rounds[0]["evidence_ids"], "n_shown": len(rounds[0]["evidence_ids"]),
                       "multihop": {k: a.trace.get("multihop", {}).get(k) for k in ("detected", "fallback", "decomposer")},
                       "raw_output": rounds[0]["raw_output"],
                       "timings": a.trace["generation"]["timings"],
                       "llm_calls": [r["llm"] for r in rounds],
                       "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None}
                rec["metrics"] = answer_metrics(rec, q, gold.get(q["id"]), cfg)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
                rows.append(rec)
                mm = rec["metrics"]
                print(sysname, llm_key, q["id"], "abst" if rec["abstained"] else "ans",
                      f"f1={mm.get('token_f1', float('nan')):.2f}", f"{rec['timings']['total_ms']:.0f}ms", flush=True)
    del base, pipe
    models.release_llm()
    return rows


def summarise_runs(rows: list[dict], cfg: dict) -> dict:
    bc = cfg["verification"]["bootstrap"]
    out = {}
    for key in dict.fromkeys((r["system"], r["llm"]) for r in rows):
        rs = [r for r in rows if (r["system"], r["llm"]) == key]
        flat = [dict(r["metrics"], **{k: 0 for k in ("token_p", "token_r", "token_f1", "em", "fig_got", "fig_tot", "n_cites",
                                                    "cites_gold_chunk", "cites_gold_doc") if k not in r["metrics"]}) for r in rs]
        out[f"{key[0]}|{key[1]}"] = {"answers": summarise_answers(flat, int(bc["n"]), int(bc["seed"])), "runtime": latency(rs)}
    return out


# ---- freeze / state hash ---------------------------------------------------------------------------------
REPORT_ONLY = {"src/nlpinv/eval/summary.py", "src/nlpinv/eval/experiments.py"}   # report writers: not part of the system


def state_hash(cfg: dict) -> str:
    code = "".join(p.read_text(encoding="utf-8") for p in sorted(Path("src/nlpinv").rglob("*.py"))
                   if p.as_posix() not in REPORT_ONLY)
    store = Path(cfg["paths"]["index"]) / "store.jsonl"
    data = hashlib.sha256(store.read_bytes()).hexdigest() if store.exists() else "no-store"
    intent = Path("models/intent")
    model = "".join(sorted(f"{p.as_posix()}:{p.stat().st_size}" for p in intent.rglob("*") if p.is_file())) if intent.exists() else ""
    return hashlib.sha256((json.dumps(cfg, sort_keys=True, default=str) + code + data + model).encode()).hexdigest()[:16]


def set_override(cfg: dict, assignment: str) -> None:
    import yaml
    key, _, val = assignment.partition("=")
    d = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        d = d[p]
    if parts[-1] not in d:
        raise SystemExit(f"--set: unknown key {key}")
    d[parts[-1]] = yaml.safe_load(val)


# ---- report ----------------------------------------------------------------------------------------------
def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def write_md(res: dict, path: Path) -> None:
    L = [f"# {res['title']}", "", f"Split `{res['split']}`: {res['n_queries']} queries ({res['n_answerable']} answerable). "
         f"Config hash `{res['state_hash']}`; overrides {res['overrides'] or 'none'}; git `{res['git']}`.", ""]
    if res.get("retrieval"):
        rt = res["retrieval"]
        L += [f"## Retrieval ({rt['n_queries']} answerable queries, gold chunks from eval.gold)", "",
              "| strategy | R@3 | R@5 | R@8 | R@10 | MRR@10 | nDCG@8 | nDCG@10 | doc R@8 | ms/query (p50) |", "|---|" + "---|" * 9]
        for s, a in rt["strategies"].items():
            o = a["overall"]
            L.append(f"| {s} | " + " | ".join(fmt(o.get(k)) for k in ("recall@3", "recall@5", "recall@8", "recall@10", "mrr@10",
                                                                       "ndcg@8", "ndcg@10", "doc_recall@8"))
                     + f" | {a['latency_ms']['p50']} |")
        L.append("")
    if res.get("answers"):
        L += ["## Answers", "",
              "| system | LLM | abstain BA [95% CI] | abstain recall | false abst. | token F1 [95% CI] | token R | gold-figure R [95% CI] | "
              "cite prec. chunk [95% CI] | cite prec. doc | unans. answered | p50 / p95 total s | GPU peak MB |", "|---|" + "---|" * 12]
        for key, v in res["answers"].items():
            s, llm = key.split("|")
            a, t = v["answers"], v["runtime"]
            ci = lambda k: f" [{fmt(a['ci95'][k][0], 2)}, {fmt(a['ci95'][k][1], 2)}]" if a["ci95"].get(k) else ""
            L.append(f"| {s} | {llm} | {fmt(a['abstain_balanced_accuracy'])}{ci('abstain_balanced_accuracy')} | {fmt(a['abstain_recall'])} | "
                     f"{fmt(a['false_abstention_rate'])} | {fmt(a['token_f1'])}{ci('token_f1')} | {fmt(a['token_recall'])} | "
                     f"{fmt(a['gold_figure_recall'])}{ci('gold_figure_recall')} | {fmt(a['citation_precision_chunk'])}{ci('citation_precision_chunk')} | "
                     f"{fmt(a['citation_precision_doc'])} | {a['unanswerable_answered']} | "
                     f"{t['total_ms']['p50'] / 1000:.1f} / {t['total_ms']['p95'] / 1000:.1f} | {t['gpu_peak_mb_max']:.0f} |")
        L += ["", "Token F1 / recall and gold-figure recall are over answerable queries, an abstention scoring 0; citation "
              "precision is over the citations of supported facts. Exact match, per-stage latency (p50/p90/p95) and evidence "
              "chunks shown are in the JSON.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def write_csv(rows: list[dict], path: Path) -> None:
    keys = ["system", "llm", "id", "type", "answerable", "abstained", "coverage", "n_shown", "conflicts",
            "token_p", "token_r", "token_f1", "em", "fig_got", "fig_tot", "n_cites", "cites_gold_chunk", "cites_gold_doc",
            "total_ms", "gpu_peak_mb", "facts"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            m = r["metrics"]
            w.writerow([r["system"], r["llm"], r["id"], r["type"], r["answerable"], r["abstained"], r["coverage"], r["n_shown"],
                        r["conflicts"]] + [m.get(k, "") if not isinstance(m.get(k), float) else round(m[k], 4)
                                           for k in keys[9:18]]
                       + [r["timings"]["total_ms"], r["gpu_peak_mb"], " || ".join(f"{t} [{', '.join(s)}]" for t, s in r["facts"])])


def _git() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def evaluate(cfg: dict, split: str, plan: list[tuple[str, list[str]]], retrieval: bool, overrides: list[str],
             name: str, final: bool = False, state: str = "", limit: int = 0) -> dict:
    """plan: [(llm key, systems)], e.g. [("llm", all systems), ("llm_small", ["full"])]."""
    queries = load_queries(split, _final_test=final)
    if limit:
        queries = queries[:limit]
    res = {"title": ("TEST (run once, frozen config)" if final else "DEV (tuning data: a fit, not a held-out result)")
                    + " — end-to-end evaluation",
           "split": split, "n_queries": len(queries), "n_answerable": sum(q["answerable"] for q in queries),
           "state_hash": state or state_hash(cfg), "overrides": overrides, "git": _git(), "top_k": cfg["retrieval"]["top_k"],
           "max_context_tokens": cfg["generation"]["max_context_tokens"], "coverage_threshold": cfg["verification"]["coverage"]["threshold"],
           "models": cfg["models"], "index_type": cfg["retrieval"]["index_type"], "chunking": cfg["chunking"]}
    t0 = time.time()
    if retrieval:
        from ..retrieval.router import Router
        router = Router.load(cfg)
        res["retrieval"] = retrieval_eval(router, queries, RET_STRATEGIES, KS, cfg)
        del router
        from .. import models
        models.release_llm()
    rows = []
    for llm, systems in plan:
        if systems:
            rows += run_answers(cfg, queries, systems, llm, R / f"{name}_runs_{llm}.jsonl")
    if rows:
        res["answers"] = summarise_runs(rows, cfg)
        write_csv(rows, R / f"{name}_per_query.csv")
    res["wall_s"] = round(time.time() - t0, 1)
    (R / f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    write_md(res, R / f"{name}.md")
    print("wrote", R / f"{name}.json")
    return res


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--systems", default=",".join(SYSTEMS), help="comma list; empty = retrieval only")
    ap.add_argument("--llm", default="llm", choices=["llm", "llm_small", "both"])
    ap.add_argument("--small-systems", default="full", help="with --llm both: systems run with the 0.5B model")
    ap.add_argument("--no-retrieval", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="DEV only: config override key.path=value")
    ap.add_argument("--tag", default="", help="DEV only: output suffix")
    ap.add_argument("--limit", type=int, default=0, help="DEV smoke test: first N queries only (output tagged smoke)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--freeze", action="store_true", help="write the freeze file for the current config + code + store")
    g.add_argument("--final-test", action="store_true", help="the one test run (frozen config)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    R.mkdir(parents=True, exist_ok=True)
    systems = [s for s in a.systems.split(",") if s]
    for s in systems:
        if s not in SYSTEMS:
            raise SystemExit(f"unknown system {s}; allowed {list(SYSTEMS)}")
    small = [s for s in a.small_systems.split(",") if s]
    for s in small:
        if s not in SYSTEMS:
            raise SystemExit(f"unknown system {s}; allowed {list(SYSTEMS)}")
    plan = [("llm", systems), ("llm_small", small)] if a.llm == "both" else [(a.llm, systems)]
    if a.freeze:
        if a.set or a.tag:
            raise SystemExit("--freeze takes the config file as it is (no --set / --tag)")
        h = state_hash(cfg)
        FREEZE.write_text(json.dumps({"state_hash": h, "git": _git(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "note": "config.yaml + src/nlpinv (report writers excluded) + store + intent model; "
                                              "run_eval --final-test must see this hash"}, indent=1), encoding="utf-8")
        print("frozen", h)
        return
    if a.final_test:
        if a.set or a.tag or a.limit:
            raise SystemExit("--final-test runs the frozen config: no --set / --tag / --limit")
        if not FREEZE.exists():
            raise SystemExit("no freeze file: run --freeze first")
        frozen = json.loads(FREEZE.read_text(encoding="utf-8"))["state_hash"]
        now = state_hash(cfg)
        if now != frozen:
            raise SystemExit(f"config/code/store changed since the freeze ({now} != {frozen}): refusing the test split")
        if (R / "eval_test.json").exists() or any(R.glob("eval_test_runs_*.jsonl")):
            raise SystemExit("test results exist: the test split is run once")
        evaluate(cfg, "test", plan, not a.no_retrieval, [], "eval_test", final=True, state=frozen)
        return
    for s in a.set:
        set_override(cfg, s)
    name = "eval_dev" + (f"_{a.tag}" if a.tag else "") + ("" if a.llm == "llm" or a.tag else f"_{a.llm}")
    if a.limit:
        name = "smoke_" + name
    evaluate(cfg, "dev", plan, not a.no_retrieval, a.set, name, limit=a.limit)


if __name__ == "__main__":
    main()
