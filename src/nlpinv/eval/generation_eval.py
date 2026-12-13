"""T10 end-to-end evaluation on eval/dev.jsonl (DEV ONLY: this script refuses any other query file).

For every dev query and both LLM sizes (models.llm 1.5B, models.llm_small 0.5B) the answer pipeline runs with the retry round
always computed, so abstention can be simulated for every coverage threshold tau without re-running the models:
    answer from round 1                          if cov1 >= tau        (abstain iff no supported fact)
    answer from rounds 1+2                       otherwise             (abstain iff cov2 < tau or no supported fact)
tau is tuned on the 1.5B runs by balanced accuracy of "abstain" against answerable=false (18 unanswerable / 24 answerable),
ties -> lower false-abstention rate, then closest to 0.5. The 0.5B model is reported at the same tau (and at its own best).

  python -m nlpinv.eval.generation_eval            run both models, write reports/results/generation_dev.json/.md,
                                                   reports/results/inference_moves_dev.jsonl (for manual labelling)
  python -m nlpinv.eval.generation_eval --report   recompute the report from the saved runs
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import numpy as np

R = Path("reports/results")
DEV = "eval/dev.jsonl"


def load_dev(path: str = DEV) -> list[dict]:
    if Path(path).resolve() != Path(DEV).resolve():
        raise SystemExit("generation_eval runs on eval/dev.jsonl only")
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def gold_number_recall(gold_answer: str, texts: list[str], cfg: dict) -> tuple[int, int]:
    """(gold answer figures found in the answer's facts + inferences, gold figures). Dates count; bare numbers too."""
    from ..reasoning.verify import match_numbers, numbers_of
    g = numbers_of(gold_answer, cfg)
    if not g or not texts:
        return 0, len(g)
    m = match_numbers(gold_answer, " ".join(texts), cfg)
    return sum(i["status"] == "matched" for i in m["items"]), len(m["items"])


def run(cfg: dict, size: str, key: str, queries: list[dict], out) -> None:
    import torch
    from .. import models
    from ..reasoning.answer import Pipeline
    name = cfg["models"][key]
    pipe = Pipeline.load(cfg, name)
    for q in queries:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        a = pipe.answer(q["question"], force_retry=True)
        rounds = a.trace["generation"]["rounds"]
        sup1 = [c for c in rounds[0]["claims"] if c["label"] == "supported"]
        sup2 = [c for r in rounds for c in r["claims"] if c["label"] == "supported"]
        inf2 = [c for r in rounds for c in r["claims"] if c.get("inference")]
        cov1 = a.trace["verification"]["coverage_round1"]["score"]
        cov2 = a.trace.get("retry", {}).get("coverage_after", cov1)
        rec = {"model": size, "id": q["id"], "type": q["type"], "answerable": q["answerable"],
               "cov1": cov1, "cov2": cov2, "n_sup1": len(sup1), "n_sup2": len(sup2),
               "aspects1": a.trace["verification"]["coverage_round1"]["aspects"],
               "aspects2": a.trace["verification"]["coverage"]["aspects"],
               "facts1": [(c["text"], c["sources"]) for c in sup1], "facts2": [(c["text"], c["sources"]) for c in sup2],
               "inferences2": [(c["text"], c["sources"], c["premise"]) for c in inf2],
               "claims": [{k: c.get(k) for k in ("text", "sources", "label", "entail", "contra", "inference", "repaired_from",
                                                  "invalid_cites")} for r in rounds for c in r["claims"]],
               "conflicts": len(a.conflicting_evidence), "timings": a.trace["generation"]["timings"],
               "llm": [r["llm"] for r in rounds],
               "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
        print(size, q["id"], "cov", cov1, "->", cov2, "sup", len(sup1), len(sup2), flush=True)
    del pipe
    models.release_llm()


def abstains(r: dict, tau: float) -> bool:
    if r["cov1"] >= tau:
        return r["n_sup1"] == 0
    return r["cov2"] < tau or r["n_sup2"] == 0


def abst_metrics(rs: list[dict], tau: float) -> dict:
    y = [not r["answerable"] for r in rs]
    p = [abstains(r, tau) for r in rs]
    tp = sum(a and b for a, b in zip(y, p)); fp = sum(b and not a for a, b in zip(y, p))
    fn = sum(a and not b for a, b in zip(y, p)); tn = sum(not a and not b for a, b in zip(y, p))
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return {"tau": round(tau, 4), "balanced_accuracy": (rec + spec) / 2, "abstain_precision": tp / (tp + fp) if tp + fp else 0.0,
            "abstain_recall": rec, "false_abstention_rate": fp / (fp + tn) if fp + tn else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def tune_tau(rs: list[dict], grid: list[float]) -> dict:
    ms = [abst_metrics(rs, t) for t in grid]
    return max(ms, key=lambda m: (round(m["balanced_accuracy"], 9), -m["false_abstention_rate"], -abs(m["tau"] - 0.5)))


def bootstrap_abst(rs: list[dict], tau: float, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    keys = ("balanced_accuracy", "abstain_precision", "abstain_recall", "false_abstention_rate")
    s = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(rs), len(rs))
        m = abst_metrics([rs[i] for i in idx], tau)
        for k in keys:
            s[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in s.items()}


def summarise(cfg: dict, rs: list[dict], tau: float, queries: dict) -> dict:
    """Answer-side numbers at threshold tau, over answerable queries that were answered."""
    ans = [r for r in rs if r["answerable"]]
    used = [r for r in ans if not abstains(r, tau)]
    got = tot = hit_doc = 0
    for r in used:
        facts = r["facts1"] if r["cov1"] >= tau else r["facts2"]
        infs = [t for t, _, _ in r["inferences2"]]
        g, n = gold_number_recall(queries[r["id"]]["answer"], [t for t, _ in facts] + infs, cfg)
        got += g; tot += n
        gold_docs = {e.split("::")[0].strip() for e in queries[r["id"]]["evidence"]}
        hit_doc += any(s.split("#")[0] in gold_docs for _, srcs in facts for s in srcs)
    claims = [c for r in rs for c in r["claims"]]
    lab = {}
    for c in claims:
        lab[c["label"]] = lab.get(c["label"], 0) + 1
    t = lambda k: [r["timings"].get(k) for r in rs if r["timings"].get(k) is not None]
    gen = [x for r in rs for x in r["llm"]]
    return {
        "answered_answerable": len(used), "answerable": len(ans),
        "gold_figure_recall_answered": round(got / tot, 4) if tot else None, "gold_figures": tot,
        "answered_with_fact_from_gold_doc": hit_doc,
        "generated_claims": len(claims), "claim_labels": lab,
        "inferences": sum(bool(c["inference"]) for c in claims),
        "citations_repaired": sum(bool(c["repaired_from"]) for c in claims),
        "claims_with_invalid_cite": sum(bool(c["invalid_cites"]) for c in claims),
        "latency_ms_median": {k: st.median(t(k)) for k in ("retrieve_ms", "r1_generate_ms", "r1_verify_ms",
                                                            "retry_retrieve_ms", "r2_generate_ms", "r2_verify_ms",
                                                            "contradictions_ms", "total_ms") if t(k)},
        "tokens_per_second_median": st.median([g["new_tokens"] / g["seconds"] for g in gen if g["seconds"]]),
        "prompt_tokens_median": st.median([g["prompt_tokens"] for g in gen]),
        "gpu_peak_mb_max": max((r["gpu_peak_mb"] or 0) for r in rs),
    }


LABELS = Path("data/labels/t10_inference_labels.jsonl")      # manual labels of inference moves (author-verified)


def figure_recall(cfg: dict, rs: list[dict], tau: float, queries: dict) -> tuple[int, int, int]:
    """(answered answerable queries, gold figures found in their facts + inferences, gold figures) at threshold tau."""
    n = got = tot = 0
    for r in rs:
        if not r["answerable"] or abstains(r, tau):
            continue
        n += 1
        facts = r["facts1"] if r["cov1"] >= tau else r["facts2"]
        g, k = gold_number_recall(queries[r["id"]]["answer"], [t for t, _ in facts] + [t for t, _, _ in r["inferences2"]], cfg)
        got += g; tot += k
    return n, got, tot


def report(cfg: dict, tag: str = "") -> dict:
    """Abstention and answer metrics at the CONFIG threshold (verification.coverage.threshold, fixed by the author's rule);
    the balanced-accuracy optimum is reported for information. The full tau curve is saved (json + csv)."""
    queries = {q["id"]: q for q in load_dev()}
    runs = R / f"generation_dev_runs{'_' + tag if tag else ''}.jsonl"
    rs = [json.loads(l) for l in runs.read_text(encoding="utf-8").splitlines() if l.strip()]
    lo, hi, step = cfg["verification"]["coverage"]["grid"]
    grid = [round(x, 4) for x in np.arange(lo, hi + 1e-9, step)]
    bc = cfg["verification"]["bootstrap"]
    tau = float(cfg["verification"]["coverage"]["threshold"])
    res = {"n_queries": len(queries), "unanswerable": sum(not q["answerable"] for q in queries.values()), "tag": tag,
           "premise_context": int(cfg["verification"].get("premise_context", 0)), "tau": tau, "models": {}}
    by = {m: [r for r in rs if r["model"] == m] for m in ("1.5B", "0.5B")}
    res["tau_best_balanced_accuracy_1.5B"] = tune_tau(by["1.5B"], grid)["tau"] if by["1.5B"] else None
    rows = []
    for m, r in by.items():
        if not r:
            continue
        curve = []
        for t in grid:
            c = abst_metrics(r, t)
            c["answered_answerable"], c["gold_figures_found"], c["gold_figures"] = figure_recall(cfg, r, t, queries)
            c["gold_figure_recall_answered"] = c["gold_figures_found"] / c["gold_figures"] if c["gold_figures"] else None
            curve.append(c)
            rows.append([m] + [c[k] for k in ("tau", "balanced_accuracy", "abstain_precision", "abstain_recall",
                                              "false_abstention_rate", "answered_answerable", "gold_figures_found",
                                              "gold_figures", "gold_figure_recall_answered")])
        res["models"][m] = {"at_tau": abst_metrics(r, tau), "bootstrap95_at_tau": bootstrap_abst(r, tau, int(bc["n"]), int(bc["seed"])),
                            "own_best": tune_tau(r, grid), "curve": curve, "summary": summarise(cfg, r, tau, queries),
                            "no_retry_at_tau": abst_metrics([dict(x, cov2=x["cov1"], n_sup2=x["n_sup1"]) for x in r], tau)}
    name = f"generation_dev{'_' + tag if tag else ''}"
    (R / f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    with open(R / f"{name}_tau_curve.csv", "w", newline="", encoding="utf-8") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["model", "tau", "balanced_accuracy", "abstain_precision", "abstain_recall", "false_abstention_rate",
                    "answered_answerable", "gold_figures_found", "gold_figures", "gold_figure_recall_answered"])
        w.writerows([[x if not isinstance(x, float) else round(x, 4) for x in row] for row in rows])
    write_md(res, R / f"{name}.md")
    # claims moved to inferences (both models), with the manual labels where they exist
    labels = {}
    if LABELS.exists():
        for l in LABELS.read_text(encoding="utf-8").splitlines():
            if l.strip():
                x = json.loads(l); labels[(x["model"], x["query"], x["claim"])] = x["label"]
    with open(R / f"inference_moves_dev{'_' + tag if tag else ''}.jsonl", "w", encoding="utf-8") as f:
        for m, r in by.items():
            for x in r:
                for t, srcs, prem in x["inferences2"]:
                    f.write(json.dumps({"model": m, "query": x["id"], "claim": t, "sources": srcs, "premise": prem,
                                        "label": labels.get((m, x["id"], t), "")}, ensure_ascii=False) + "\n")
    return res


def write_md(res: dict, path: Path) -> None:
    L = ["# T10 answer pipeline on eval/dev.jsonl (DEV: tuning data, a fit, not a held-out result)", "",
         f"{res['n_queries']} queries, {res['unanswerable']} unanswerable. Coverage threshold **tau = {res['tau']}** (config; "
         f"chosen by balanced accuracy of abstention on the 1.5B runs). Balanced-accuracy optimum of this run: "
         f"{res['tau_best_balanced_accuracy_1.5B']}. Premise context: {res['premise_context']}.", "",
         "| model | balanced acc. | abstain precision | abstain recall | false-abstention rate | tp/fp/fn/tn | own best tau (BA) | BA without retry |",
         "|---|---|---|---|---|---|---|---|"]
    for m, d in res["models"].items():
        a, ci = d["at_tau"], d["bootstrap95_at_tau"]
        c = lambda k: f"{a[k]:.2f} [{ci[k][0]:.2f}, {ci[k][1]:.2f}]"
        L.append(f"| {m} | {c('balanced_accuracy')} | {c('abstain_precision')} | {c('abstain_recall')} | "
                 f"{c('false_abstention_rate')} | {a['tp']}/{a['fp']}/{a['fn']}/{a['tn']} | {d['own_best']['tau']} "
                 f"({d['own_best']['balanced_accuracy']:.2f}) | {d['no_retry_at_tau']['balanced_accuracy']:.2f} |")
    L += ["", "Brackets: bootstrap 95% intervals over queries (2,000 resamples).", "", "## Answers and verification", "",
          "| model | answered / answerable | gold-figure recall (answered) | fact cites a gold doc | claims: supported / unsupported / contradicted / uncited | inferences | citations repaired | median ms: retrieve / gen r1 / verify r1 / total | tokens/s | GPU peak MB |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m, d in res["models"].items():
        s = d["summary"]; lb = s["claim_labels"]; lt = s["latency_ms_median"]
        L.append(f"| {m} | {s['answered_answerable']} / {s['answerable']} | {s['gold_figure_recall_answered']} (of {s['gold_figures']}) | "
                 f"{s['answered_with_fact_from_gold_doc']} | {lb.get('supported', 0)} / {lb.get('unsupported', 0)} / "
                 f"{lb.get('contradicted', 0)} / {lb.get('uncited', 0)} | {s['inferences']} | {s['citations_repaired']} | "
                 f"{lt.get('retrieve_ms', 0):.0f} / {lt.get('r1_generate_ms', 0):.0f} / {lt.get('r1_verify_ms', 0):.0f} / "
                 f"{lt.get('total_ms', 0):.0f} | {s['tokens_per_second_median']:.1f} | {s['gpu_peak_mb_max']:.0f} |")
    L += ["", "Total latency includes the retry round, which this evaluation always computes (force_retry) to simulate every tau; "
          "with the configured tau only queries below it pay for it.", "", "## Tau curve", "",
          "| model | tau | balanced acc. | false-abstention rate | abstain recall | answered / 24 | gold figures found / in answered |",
          "|---|---|---|---|---|---|---|"]
    for m, d in res["models"].items():
        for c in d["curve"]:
            L.append(f"| {m} | {c['tau']} | {c['balanced_accuracy']:.2f} | {c['false_abstention_rate']:.2f} | "
                     f"{c['abstain_recall']:.2f} | {c['answered_answerable']} | {c['gold_figures_found']} / {c['gold_figures']} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description="T10 dev evaluation (abstention, both LLM sizes)")
    ap.add_argument("--report", action="store_true", help="only recompute the report from saved runs")
    ap.add_argument("--models", default="1.5B,0.5B")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--tag", default="", help="suffix for runs and report files (experiments)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    runs = R / f"generation_dev_runs{'_' + a.tag if a.tag else ''}.jsonl"
    if not a.report:
        queries = load_dev()
        done = set()
        if runs.exists():
            done = {(json.loads(l)["model"], json.loads(l)["id"]) for l in runs.read_text(encoding="utf-8").splitlines() if l.strip()}
        with open(runs, "a", encoding="utf-8") as out:
            for size, key in (("1.5B", "llm"), ("0.5B", "llm_small")):
                if size in a.models.split(","):
                    todo = [q for q in queries if (size, q["id"]) not in done]
                    if todo:
                        run(cfg, size, key, todo, out)
    res = report(cfg, a.tag)
    print(json.dumps({m: {"tau": res["tau"], **{k: round(v, 3) for k, v in d["at_tau"].items() if isinstance(v, float)}}
                      for m, d in res["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
