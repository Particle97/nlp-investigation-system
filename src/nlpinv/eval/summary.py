"""T11 §G summary: reads the dev experiment results, applies the pre-set selection rule, writes
reports/results/exp_summary_dev.json/.md and reports/figures/*.png. Reads DEV results only.

Selection rule (fixed before any sweep ran; see docs/tickets/T11.md):
  retrieval settings (chunk size, embedding model, index type, top-k for retrieval)
      primary = chunk Recall@8 of the system's retrieval, secondary = MRR@10
  generation settings (LLM size, top-k for generation, context length)
      primary = abstention balanced accuracy, secondary = gold-figure recall
  A setting moves away from the current config value only if the candidate is better on the primary metric, not worse on
  the secondary, and fits in 6 GB. For chunk size and embedding model (a change would rebuild T04 enrichment and invalidate
  the T08-T10 dev tuning) the primary gain must also be >= 0.10.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

R = Path("reports/results")
FIG = Path("reports/figures")
VRAM_MB = 6144
BIG_GAIN = 0.10
# reference palette (dataviz skill, light surface): fixed categorical order
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _load(name: str) -> dict | None:
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def decide(cands: dict, current, primary: str, secondary: str, min_gain: float = 0.0, fits=lambda v: True) -> dict:
    """cands: value -> metrics. Returns the chosen value and why."""
    cur = cands.get(current)
    if cur is None:
        return {"chosen": current, "why": "current value not measured"}
    best, why = current, "kept: no candidate beats the current value under the rule"
    for v, m in cands.items():
        if v == current or m.get(primary) is None or not fits(v):
            continue
        gain = m[primary] - cur[primary]
        if gain > 0 and gain >= min_gain and (m.get(secondary) is None or cur.get(secondary) is None or m[secondary] >= cur[secondary]):
            if best == current or m[primary] > cands[best][primary]:
                best, why = v, f"changed: {primary} {cur[primary]:.3f} -> {m[primary]:.3f} (gain {gain:+.3f}), {secondary} not worse"
    return {"chosen": best, "why": why, "primary": primary, "secondary": secondary, "min_gain": min_gain,
            "values": {str(k): {primary: v.get(primary), secondary: v.get(secondary)} for k, v in cands.items()}}


def _style(ax, title: str, xlabel: str, ylabel: str):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)


def _save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)


def _bars(ax, labels, series: dict, ylim=None, fmt="{:.2f}"):
    import numpy as np
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(labels))
    for i, (name, vals) in enumerate(series.items()):
        b = ax.bar(x + (i - (n - 1) / 2) * w, [0 if v is None else v for v in vals], w * 0.92, color=C[i], label=name)
        for rect, v in zip(b, vals):
            if v is not None:
                ax.annotate(fmt.format(v), (rect.get_x() + rect.get_width() / 2, rect.get_height()), ha="center", va="bottom",
                            fontsize=7, color=INK2, xytext=(0, 1), textcoords="offset points")
    ax.set_xticks(x, labels)
    if ylim:
        ax.set_ylim(*ylim)
    if n > 1:
        ax.legend(fontsize=8, frameon=False)


def ov(res: dict, strat: str, k: str) -> float | None:
    try:
        return res["strategies"][strat]["overall"][k]
    except (KeyError, TypeError):
        return None


def ans(res: dict | None, key: str = "full|llm") -> dict | None:
    if not res or key not in res.get("answers", {}):
        return None
    a, t = res["answers"][key]["answers"], res["answers"][key]["runtime"]
    return {"balanced_accuracy": a["abstain_balanced_accuracy"], "gold_figure_recall": a["gold_figure_recall"],
            "token_f1": a["token_f1"], "citation_precision_chunk": a["citation_precision_chunk"],
            "false_abstention_rate": a["false_abstention_rate"], "abstain_recall": a["abstain_recall"],
            "p50_s": t["total_ms"]["p50"] / 1000, "p95_s": t["total_ms"]["p95"] / 1000,
            "generate_p50_s": t["r1_generate_ms"]["p50"] / 1000, "gpu_peak_mb": t["gpu_peak_mb_max"],
            "prompt_tokens_median": t["prompt_tokens_median"], "evidence_chunks_shown_median": t["evidence_chunks_shown_median"],
            "tokens_per_s_median": t["tokens_per_s_median"], "ci95": a["ci95"]}


def summarise(cfg: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out: dict = {"source": "DEV results only (eval/dev.jsonl)", "rule": __doc__.split("Selection rule")[1].strip(), "axes": {}}
    L = ["# §G resource and design experiments (DEV only)", "",
         "Every number below is a DEV result (eval/dev.jsonl: 42 queries, 24 answerable). With 24 answerable queries one query "
         "moves Recall@8 by about 0.04, so small differences are noise. Selection rule, fixed before the sweeps:", "",
         "> " + out["rule"].replace("\n", " "), ""]
    ev = _load("eval_dev.json")

    # ---- model size -------------------------------------------------------------------------------
    small = _load("eval_dev_llm_small.json")
    g = _load("generation_dev.json")
    ms = {"Qwen2.5-1.5B": ans(ev), "Qwen2.5-0.5B": ans(small, "full|llm_small")}
    if all(ms.values()):
        d = decide({"1.5B": ms["Qwen2.5-1.5B"], "0.5B": ms["Qwen2.5-0.5B"]}, "1.5B", "balanced_accuracy", "gold_figure_recall",
                   fits=lambda v: True)
        out["axes"]["llm"] = {"results": ms, "decision": d, "files": ["eval_dev.json", "eval_dev_llm_small.json"],
                              "reused_t10": {k: g.get(k) for k in ("models", "tau")} if g else None}
        L += ["## LLM size (Qwen2.5 1.5B vs 0.5B, full system, tau 0.7)", "",
              "| model | abstain BA | false abst. | gold-figure R | token F1 | cite prec. chunk | p50 / p95 s | generate p50 s | tok/s | GPU peak MB |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for n, m in ms.items():
            L.append(f"| {n} | {m['balanced_accuracy']:.3f} | {m['false_abstention_rate']:.3f} | {m['gold_figure_recall']:.3f} | "
                     f"{m['token_f1']:.3f} | {m['citation_precision_chunk']:.3f} | {m['p50_s']:.1f} / {m['p95_s']:.1f} | "
                     f"{m['generate_p50_s']:.1f} | {m['tokens_per_s_median']} | {m['gpu_peak_mb']:.0f} |")
        L += ["", f"Decision: **{d['chosen']}** ({d['why']}). Sources: `eval_dev.json`, `eval_dev_llm_small.json` "
              "(T10's own size comparison: `generation_dev.json`).", ""]
        fig, axs = plt.subplots(1, 3, figsize=(10, 3))
        names = list(ms)
        _bars(axs[0], ["abstain BA", "gold-fig R", "token F1"], {n: [ms[n]["balanced_accuracy"], ms[n]["gold_figure_recall"], ms[n]["token_f1"]] for n in names}, (0, 1.05))
        _style(axs[0], "Quality (dev)", "", "score")
        _bars(axs[1], names, {"p50": [ms[n]["p50_s"] for n in names]}, fmt="{:.1f}")
        _style(axs[1], "Latency per query, p50", "", "seconds")
        _bars(axs[2], names, {"peak": [ms[n]["gpu_peak_mb"] / 1024 for n in names]}, (0, 6.2), fmt="{:.1f}")
        axs[2].axhline(6.0, color=INK2, linestyle="--", linewidth=1); axs[2].text(1.4, 5.75, "6 GB card", fontsize=7, color=INK2, ha="right")
        _style(axs[2], "GPU peak memory", "", "GB")
        _save(fig, "model_size.png")

    # ---- chunk size ---------------------------------------------------------------------------------
    ch = _load("exp_chunk_size_dev.json")
    if ch:
        sizes = list(ch["sizes"])
        strats = ch["strategies"]
        cands = {int(s): {"recall@8": ov(ch["sizes"][s]["retrieval"], "routed", "recall@8"),
                          "mrr@10": ov(ch["sizes"][s]["retrieval"], "routed", "mrr@10")} for s in sizes}
        d = decide(cands, int(cfg["chunking"]["size_tokens"]), "recall@8", "mrr@10", BIG_GAIN)
        out["axes"]["chunk_size"] = {"decision": d, "files": ["exp_chunk_size_dev.json"]}
        L += [f"## Chunk size (TEXT documents re-chunked, CSV/JSON rows unchanged; retrieval only: BM25 + dense, no graph; {ch['sizes'][sizes[0]]['retrieval']['n_queries']} answerable dev queries)", "",
              f"Embedding model `{ch['embedding']}` reads at most {ch['embedding_max_seq_length']} word pieces: 512-token chunks are "
              "truncated for the dense retriever (BM25 sees all of them).", "",
              "| size / overlap | chunks | index MB | " + " | ".join(f"{s} R@8" for s in strats) + " | routed MRR@10 | routed nDCG@10 | routed ms p50 |",
              "|---|---|---|" + "---|" * (len(strats) + 3)]
        for s in sizes:
            x = ch["sizes"][s]; r = x["retrieval"]
            L.append(f"| {s} / {x['overlap']} | {x['chunks']} | {x['index_mb']} | " + " | ".join(f"{ov(r, st, 'recall@8'):.3f}" for st in strats)
                     + f" | {ov(r, 'routed', 'mrr@10'):.3f} | {ov(r, 'routed', 'ndcg@10'):.3f} | {r['strategies']['routed']['latency_ms']['p50']} |")
        L += ["", f"Decision: **{d['chosen']}** ({d['why']}). Source: `exp_chunk_size_dev.json`.", ""]
        fig, axs = plt.subplots(1, len(strats), figsize=(3 * len(strats), 3), sharey=True)
        for ax, st in zip(axs, strats):
            for i, s in enumerate(sizes):
                ks = ch["ks"]
                ax.plot(ks, [ov(ch["sizes"][s]["retrieval"], st, f"recall@{k}") for k in ks], color=C[i], linewidth=2, marker="o",
                        markersize=4, label=f"{s} tokens")
            _style(ax, st, "k", "Recall@k" if st == strats[0] else "")
            ax.set_ylim(0, 1)
        axs[0].legend(fontsize=8, frameon=False)
        _save(fig, "chunk_size.png")

    # ---- embedding model ------------------------------------------------------------------------------
    em = _load("exp_embedding_dev.json")
    if em:
        names = list(em["models"])
        cands = {n: {"recall@8": ov(em["models"][n]["retrieval"], "routed", "recall@8"),
                     "mrr@10": ov(em["models"][n]["retrieval"], "routed", "mrr@10")} for n in names}
        d = decide(cands, cfg["models"]["embedding"], "recall@8", "mrr@10", BIG_GAIN)
        out["axes"]["embedding"] = {"decision": d, "files": ["exp_embedding_dev.json"]}
        L += ["## Embedding model (dense index over the 3,323 TEXT chunks, 256 tokens; BM25 + graph over all chunks)", "",
              "| model | dim | params M | max tokens | embed chunks/s | dense index MB | dense R@8 | dense MRR@10 | hybrid R@8 | routed R@8 | routed MRR@10 | dense ms p50 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            x = em["models"][n]; r = x["retrieval"]
            L.append(f"| {n} | {x['dim']} | {x['params_m']} | {x['max_seq_length']} | {x['embed_chunks_per_s'] or 'cached'} | {x['dense_dir_mb']} | "
                     f"{ov(r, 'dense', 'recall@8'):.3f} | {ov(r, 'dense', 'mrr@10'):.3f} | {ov(r, 'hybrid', 'recall@8'):.3f} | "
                     f"{ov(r, 'routed', 'recall@8'):.3f} | {ov(r, 'routed', 'mrr@10'):.3f} | {r['strategies']['dense']['latency_ms']['p50']} |")
        L += ["", f"Decision: **{d['chosen']}** ({d['why']}). Source: `exp_embedding_dev.json`. {em['note']}", ""]
        fig, ax = plt.subplots(figsize=(6, 3))
        _bars(ax, ["dense R@8", "dense MRR@10", "hybrid R@8", "routed R@8"],
              {n.split("/")[-1]: [ov(em["models"][n]["retrieval"], s, k) for s, k in
                                  (("dense", "recall@8"), ("dense", "mrr@10"), ("hybrid", "recall@8"), ("routed", "recall@8"))] for n in names}, (0, 1.05))
        _style(ax, "Embedding model (dev)", "", "score")
        _save(fig, "embedding.png")

    # ---- flat vs HNSW ---------------------------------------------------------------------------------
    ix = _load("exp_index_dev.json")
    fh = _load("flat_vs_hnsw_dev.json")
    if ix:
        types = list(ix["types"])
        cands = {t: {"recall@8": ov(ix["types"][t]["retrieval"], "routed", "recall@8"),
                     "mrr@10": ov(ix["types"][t]["retrieval"], "routed", "mrr@10")} for t in types}
        d = decide(cands, cfg["retrieval"]["index_type"], "recall@8", "mrr@10")
        out["axes"]["index_type"] = {"decision": d, "files": ["exp_index_dev.json", "flat_vs_hnsw_dev.json"]}
        L += [f"## Exact (flat) vs approximate (HNSW M={ix['hnsw']['M']}, efSearch={ix['hnsw']['ef_search']}) dense index, {ix['chunks']} chunks", "",
              "| index | file MB | dense R@8 | dense MRR@10 | routed R@8 | routed MRR@10 | dense ms p50 | routed ms p50 |", "|---|---|---|---|---|---|---|---|"]
        for t in types:
            r = ix["types"][t]["retrieval"]
            L.append(f"| {t} | {ix['types'][t]['index_mb']} | {ov(r, 'dense', 'recall@8'):.3f} | {ov(r, 'dense', 'mrr@10'):.3f} | "
                     f"{ov(r, 'routed', 'recall@8'):.3f} | {ov(r, 'routed', 'mrr@10'):.3f} | {r['strategies']['dense']['latency_ms']['p50']} | "
                     f"{r['strategies']['routed']['latency_ms']['p50']} |")
        if fh:
            L += ["", f"Reused T05 check (`flat_vs_hnsw_dev.json`, {fh['queries']} older dev queries): top-8 overlap with exact search "
                  f"{fh['overlap_at_k_mean']} (min {fh['overlap_at_k_min']}), index search {fh['flat_index_ms_per_query']} ms flat; "
                  f"HNSW build {fh['hnsw_sync_s']} s vs flat {fh['flat_sync_s']} s. efSearch sweep: "
                  + ", ".join(f"{e['ef_search']}: {e['overlap_at_k']:.2f}" for e in fh["ef_search_sweep"]) + "."]
        L += ["", f"Decision: **{d['chosen']}** ({d['why']}).", ""]
        if fh:
            fig, ax = plt.subplots(figsize=(5, 3))
            sw = fh["ef_search_sweep"]
            ax.plot([e["ef_search"] for e in sw], [e["overlap_at_k"] for e in sw], color=C[0], linewidth=2, marker="o", markersize=4)
            ax.set_xscale("log", base=2)
            ax.set_ylim(0, 1.05)
            _style(ax, "HNSW: top-8 overlap with exact search", "efSearch", "overlap@8")
            _save(fig, "hnsw_ef_search.png")

    # ---- top-k ---------------------------------------------------------------------------------------
    if ev and ev.get("retrieval"):
        rt = ev["retrieval"]
        ks = rt["ks"]
        gen = {8: ans(ev)}
        for k in ks:
            if k != 8:
                gen[k] = ans(_load(f"eval_dev_k{k}.json"))
        gen = {k: v for k, v in gen.items() if v}
        d_ret = decide({k: {"recall@k": ov(rt, "routed_multihop", f"recall@{k}"), "mrr": ov(rt, "routed_multihop", f"mrr@{k}")} for k in ks},
                       int(cfg["retrieval"]["top_k"]), "recall@k", "mrr")
        d_gen = decide(gen, int(cfg["retrieval"]["top_k"]), "balanced_accuracy", "gold_figure_recall")
        out["axes"]["top_k"] = {"generation": gen, "decision": d_gen, "retrieval_only_note": d_ret,
                                "files": ["eval_dev.json"] + [f"eval_dev_k{k}.json" for k in gen if k != 8]}
        L += [f"## Retrieval depth top-k ({rt['n_queries']} answerable dev queries)", "",
              "| strategy | " + " | ".join(f"R@{k}" for k in ks) + " | " + " | ".join(f"nDCG@{k}" for k in ks) + " | MRR@10 | ms p50 |",
              "|---|" + "---|" * (2 * len(ks) + 2)]
        for s, a in rt["strategies"].items():
            L.append(f"| {s} | " + " | ".join(f"{ov(rt, s, f'recall@{k}'):.3f}" for k in ks) + " | "
                     + " | ".join(f"{ov(rt, s, f'ndcg@{k}'):.3f}" for k in ks) + f" | {ov(rt, s, 'mrr@10'):.3f} | {a['latency_ms']['p50']} |")
        L += ["", "Generation with top-k chunks (full system, 1.5B; the evidence budget is generation.max_context_tokens):", "",
              "| k | chunks shown (median) | prompt tokens (median) | abstain BA | gold-figure R | token F1 | cite prec. chunk | p50 s | GPU peak MB |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k in sorted(gen):
            m = gen[k]
            L.append(f"| {k} | {m['evidence_chunks_shown_median']} | {m['prompt_tokens_median']} | {m['balanced_accuracy']:.3f} | "
                     f"{m['gold_figure_recall']:.3f} | {m['token_f1']:.3f} | {m['citation_precision_chunk']:.3f} | {m['p50_s']:.1f} | {m['gpu_peak_mb']:.0f} |")
        L += ["", f"Decision (generation rule): **{d_gen['chosen']}** ({d_gen['why']}). Retrieval alone keeps improving with k "
              "(more chunks, more chances), so it cannot pick k; the generation rule does.", ""]
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
        for i, s in enumerate(rt["strategies"]):
            axs[0].plot(ks, [ov(rt, s, f"recall@{k}") for k in ks], color=C[i], linewidth=2, marker="o", markersize=4, label=s)
        axs[0].set_ylim(0, 1); axs[0].legend(fontsize=7, frameon=False)
        _style(axs[0], "Retrieval Recall@k (dev)", "k", "Recall@k")
        kk = sorted(gen)
        for i, (lab, key) in enumerate((("abstain BA", "balanced_accuracy"), ("gold-figure R", "gold_figure_recall"), ("token F1", "token_f1"))):
            axs[1].plot(kk, [gen[k][key] for k in kk], color=C[i], linewidth=2, marker="o", markersize=4, label=lab)
        axs[1].set_ylim(0, 1); axs[1].legend(fontsize=7, frameon=False)
        _style(axs[1], "Answers vs top-k (full system, 1.5B)", "top-k", "score")
        _save(fig, "top_k.png")

    # ---- context length --------------------------------------------------------------------------------
    cur_ctx = int(cfg["generation"]["max_context_tokens"])
    ctx = {cur_ctx: ans(ev)}
    for c in (1024, 2048, 4096):
        if c != cur_ctx:
            ctx[c] = ans(_load(f"eval_dev_ctx{c}.json"))
    ctx = {k: v for k, v in ctx.items() if v}
    if len(ctx) > 1:
        d = decide(ctx, cur_ctx, "balanced_accuracy", "gold_figure_recall", fits=lambda v: ctx[v]["gpu_peak_mb"] < VRAM_MB)
        out["axes"]["context"] = {"results": ctx, "decision": d, "files": ["eval_dev.json"] + [f"eval_dev_ctx{c}.json" for c in ctx if c != cur_ctx]}
        L += ["## Context length (evidence budget in LLM tokens; full system, 1.5B, top-k 8)", "",
              "| max context tokens | chunks shown | prompt tokens (median) | abstain BA | gold-figure R | token F1 | p50 s | generate p50 s | GPU peak MB |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(ctx):
            m = ctx[c]
            L.append(f"| {c} | {m['evidence_chunks_shown_median']} | {m['prompt_tokens_median']} | {m['balanced_accuracy']:.3f} | "
                     f"{m['gold_figure_recall']:.3f} | {m['token_f1']:.3f} | {m['p50_s']:.1f} | {m['generate_p50_s']:.1f} | {m['gpu_peak_mb']:.0f} |")
        L += ["", f"Decision: **{d['chosen']}** ({d['why']}).", ""]
        cs = sorted(ctx)
        fig, axs = plt.subplots(1, 3, figsize=(10, 3))
        for i, (lab, key) in enumerate((("abstain BA", "balanced_accuracy"), ("gold-figure R", "gold_figure_recall"), ("token F1", "token_f1"))):
            axs[0].plot(cs, [ctx[c][key] for c in cs], color=C[i], linewidth=2, marker="o", markersize=4, label=lab)
        axs[0].set_ylim(0, 1); axs[0].legend(fontsize=7, frameon=False); axs[0].set_xticks(cs)
        _style(axs[0], "Quality (dev)", "max context tokens", "score")
        axs[1].plot(cs, [ctx[c]["generate_p50_s"] for c in cs], color=C[0], linewidth=2, marker="o", markersize=4)
        axs[1].set_xticks(cs); axs[1].set_ylim(bottom=0)
        _style(axs[1], "Generation latency p50", "max context tokens", "seconds")
        axs[2].plot(cs, [ctx[c]["gpu_peak_mb"] / 1024 for c in cs], color=C[0], linewidth=2, marker="o", markersize=4)
        axs[2].axhline(6.0, color=INK2, linestyle="--", linewidth=1); axs[2].set_ylim(0, 6.3); axs[2].set_xticks(cs)
        _style(axs[2], "GPU peak memory", "max context tokens", "GB")
        _save(fig, "context_length.png")

    # ---- joint top-k x context (author's decision after the one-axis sweeps) -------------------------------
    joint_files = {(8, 2048): "eval_dev.json", (3, 2048): "eval_dev_k3.json", (8, 4096): "eval_dev_k8ctx4096.json",
                   (3, 4096): "eval_dev_k3ctx4096.json"}
    joint = {kc: ans(_load(f)) for kc, f in joint_files.items()}
    if all(joint.values()):
        step = 1 / (2 * min(18, 24))                       # one query flips BA by 1/(2*18) = 0.028 at most
        order = sorted(joint, key=lambda kc: (-round(joint[kc]["balanced_accuracy"], 9), -joint[kc]["gold_figure_recall"]))
        best, second = order[0], order[1]
        gap = joint[best]["balanced_accuracy"] - joint[second]["balanced_accuracy"]
        chosen, why = best, f"highest abstention BA ({joint[best]['balanced_accuracy']:.3f})"
        if gap <= step + 1e-9:
            lighter = min((best, second), key=lambda kc: (joint[kc]["gpu_peak_mb"], joint[kc]["p50_s"]))
            why = (f"top two within one query (BA {joint[best]['balanced_accuracy']:.3f} vs {joint[second]['balanced_accuracy']:.3f}, "
                   f"gap {gap:.3f} <= {step:.3f}): the lower-memory / lower-latency one is preferred "
                   f"(GPU peak {joint[lighter]['gpu_peak_mb']:.0f} MB, p50 {joint[lighter]['p50_s']:.1f} s)")
            if lighter != best:
                why += f"; without the one-query rule, BA + gold-figure tie-breaker would pick k={best[0]}, {best[1]} tokens"
            chosen = lighter
        out["axes"]["joint_topk_context"] = {
            "candidates": {f"k{k}_ctx{c}": dict(m, file=joint_files[(k, c)]) for (k, c), m in joint.items()},
            "order": [f"k{k}_ctx{c}" for k, c in order], "one_query_step": round(step, 4),
            "decision": {"chosen": {"top_k": chosen[0], "max_context_tokens": chosen[1]}, "why": why},
            "files": list(joint_files.values())}
        out["axes"]["top_k"]["decision"] = {"chosen": chosen[0], "why": "joint top-k x context decision"}
        if "context" in out["axes"]:
            out["axes"]["context"]["decision"] = {"chosen": chosen[1], "why": "joint top-k x context decision"}
        out["axes"]["top_k"]["files"] = list(joint_files.values())
        if "context" in out["axes"]:
            out["axes"]["context"]["files"] = list(joint_files.values())
        rep = _load("eval_dev_ctx4096.json")
        L += ["## Joint choice: top-k x context length (full system, 1.5B, tau 0.7)", "",
              "The one-axis sweeps picked k=3 (at 2k context) and 4k context (at k=8), which pull in opposite directions, so all "
              "four combinations were measured and ranked by abstention balanced accuracy, gold-figure recall as tie-breaker; if "
              "the best two are within one query (BA step 1/(2x18) = 0.028), the lower-memory / lower-latency one is preferred "
              "(author's rule, set before the two combined runs).", "",
              "| top-k | max context | chunks shown | prompt tokens | abstain BA [95% CI] | gold-figure R [95% CI] | token F1 [95% CI] | "
              "cite prec. chunk | p50 / p95 s | GPU peak MB | file |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for kc in order:
            m = joint[kc]
            ci = lambda k_: f"[{m['ci95'][k_][0]:.2f}, {m['ci95'][k_][1]:.2f}]"
            L.append(f"| {kc[0]} | {kc[1]} | {m['evidence_chunks_shown_median']} | {m['prompt_tokens_median']} | "
                     f"{m['balanced_accuracy']:.3f} {ci('abstain_balanced_accuracy')} | {m['gold_figure_recall']:.3f} {ci('gold_figure_recall')} | "
                     f"{m['token_f1']:.3f} {ci('token_f1')} | {m['citation_precision_chunk']:.3f} | {m['p50_s']:.1f} / {m['p95_s']:.1f} | "
                     f"{m['gpu_peak_mb']:.0f} | `{joint_files[kc]}` |")
        if rep:
            a1, a2 = ans(rep), joint[(8, 4096)]
            L += ["", f"Replicate: the earlier k=8 / 4096 run (`eval_dev_ctx4096.json`) gave BA {a1['balanced_accuracy']:.3f}, gold-figure R "
                  f"{a1['gold_figure_recall']:.3f}, p50 {a1['p50_s']:.1f} s; the re-run {a2['balanced_accuracy']:.3f}, {a2['gold_figure_recall']:.3f}, "
                  f"{a2['p50_s']:.1f} s (greedy decoding: quality should repeat exactly, latency varies run to run)."]
        L += ["", f"Decision: **top_k {chosen[0]}, max_context_tokens {chosen[1]}** — {why}.", ""]

    # ---- latency breakdown ------------------------------------------------------------------------------
    if ev and ev.get("answers"):
        stages = ("retrieve_ms", "r1_generate_ms", "r1_verify_ms", "contradictions_ms")
        keys = list(ev["answers"])
        L += ["## Latency per stage (dev, p50 ms; total p50 / p95)", "",
              "| system | retrieve (+multi-hop) | generate | verify | contradictions | total p50 | total p95 | retry rounds |", "|---|---|---|---|---|---|---|---|"]
        for k in keys:
            t = ev["answers"][k]["runtime"]
            L.append(f"| {k.split('|')[0]} | " + " | ".join(f"{t[s]['p50']:.0f}" for s in stages)
                     + f" | {t['total_ms']['p50']:.0f} | {t['total_ms']['p95']:.0f} | {t['retry_rounds']} |")
        L.append("")
        fig, ax = plt.subplots(figsize=(8, 3.2))
        left = [0.0] * len(keys)
        for i, s in enumerate(stages):
            vals = [ev["answers"][k]["runtime"][s]["p50"] / 1000 for k in keys]
            ax.barh([k.split("|")[0] for k in keys], vals, left=left, color=C[i], label=s.replace("_ms", "").replace("r1_", ""),
                    edgecolor="white", linewidth=2)
            left = [a + b for a, b in zip(left, vals)]
        ax.legend(fontsize=7, frameon=False, ncol=4, loc="lower right")
        ax.invert_yaxis()
        _style(ax, "Per-stage latency p50 (dev, 1.5B; stage p50s stacked)", "seconds", "")
        ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
        _save(fig, "latency_stages.png")

    # ---- final config ------------------------------------------------------------------------------------
    final = {"models.llm": cfg["models"]["llm"], "chunking.size_tokens": cfg["chunking"]["size_tokens"],
             "retrieval.top_k": cfg["retrieval"]["top_k"], "models.embedding": cfg["models"]["embedding"],
             "retrieval.index_type": cfg["retrieval"]["index_type"],
             "generation.max_context_tokens": cfg["generation"]["max_context_tokens"]}
    out["final_config"] = final
    axis_of = {"models.llm": "llm", "chunking.size_tokens": "chunk_size", "retrieval.top_k": "top_k",
               "models.embedding": "embedding", "retrieval.index_type": "index_type", "generation.max_context_tokens": "context"}
    L += ["## Final configuration (config.yaml)", "", "| key | value in config.yaml | chosen by the rule | evidence |", "|---|---|---|---|"]
    for k, v in final.items():
        a = out["axes"].get(axis_of[k], {})
        ch_ = a.get("decision", {}).get("chosen")
        if axis_of[k] == "llm" and ch_ == "1.5B":
            ch_ = cfg["models"]["llm"] if "1.5B" in cfg["models"]["llm"] else ch_
        L.append(f"| `{k}` | `{v}` | `{ch_}` | {', '.join('`' + f + '`' for f in a.get('files', []))} |")
    out["config_matches_rule"] = all(
        str(out["axes"].get(axis_of[k], {}).get("decision", {}).get("chosen")) in (str(v), "1.5B" if "1.5B" in str(v) else "")
        for k, v in final.items() if axis_of[k] in out["axes"])
    L += ["", f"config.yaml matches every rule decision: **{out['config_matches_rule']}**.", ""]
    (R / "exp_summary_dev.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    (R / "exp_summary_dev.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", R / "exp_summary_dev.md", "config_matches_rule:", out["config_matches_rule"])
    return out
