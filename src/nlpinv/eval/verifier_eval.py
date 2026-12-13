"""Independent evaluation of the T10 claim verifier on eval/verifier_claims.jsonl (exam §4F "evaluate independently").

No retrieval, no generation: each claim is checked against the evidence of its row ("DOC :: verbatim quote"), in two
settings (labels are relative to the quotes, eval/README.md; they are not changed):
  chunk  (PRIMARY, chosen before any test result) the chunk(s) of the index that contain each quote, handled exactly as the
         answer pipeline handles a cited chunk (verify.chunk_item: most related prose sentences as NLI premises, the whole
         chunk for name grounding). The LLM self-check reads the whole chunk(s).
  quote  the quotes alone (verify.quote_item), as the labeller saw them.
Thresholds are tuned per setting on the dev split; config verification.thresholds holds the chunk-setting "full" system.

  python -m nlpinv.eval.verifier_eval --tune         DEV split: tune each system's thresholds, write
                                                     reports/results/verifier_dev.json/.md and the freeze file
  python -m nlpinv.eval.verifier_eval --final-test   TEST split, ONCE: refuses unless the current config + code hash equals
                                                     the freeze file, and refuses if the test report already exists
Systems
  llm_selfcheck_<size>   the LLM (models.llm 1.5B / models.llm_small 0.5B) asked "supported / unsupported / contradicted?"
  nli_raw_argmax         NLI argmax on the raw texts (no number normalisation, no threshold)
  nli_norm_argmax        NLI argmax on number-normalised texts
  nli_norm_tuned         normalised NLI with tuned thresholds (= full verifier minus numbers minus grounding)
  full                   numbers + grounding + normalised NLI, tuned thresholds (the system)
  full_minus_numeric     ablation, re-tuned        full_minus_grounding   ablation, re-tuned
Metrics: per-label precision / recall / F1, macro-F1, accuracy, and the binary "supported vs not" P/R/F1 (the decision that
keeps or drops a claim). Test report: bootstrap 95% percentile intervals over claims (verification.bootstrap).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from ..reasoning.verify import LABELS, Thresholds, Variant, Verifier, tune

R = Path("reports/results")
FREEZE = R / "verifier_freeze.json"
SYSTEM_VARIANTS = {
    "nli_norm_tuned": Variant(numeric=False, grounding=False, normalise=True, name="nli_norm_tuned"),
    "full": Variant(name="full"),
    "full_minus_numeric": Variant(numeric=False, name="full_minus_numeric"),
    "full_minus_grounding": Variant(grounding=False, name="full_minus_grounding"),
}
SELF_CHECK = ("You check claims against evidence. Answer with exactly one word: supported (the evidence states the whole claim), "
              "unsupported (the evidence does not state it), or contradicted (the evidence says something incompatible).")


def chunk_texts(cfg: dict) -> dict[str, list[tuple[str, str]]]:
    """doc_id -> [(chunk_id, text)] from the built store (whitespace collapsed, as the pipeline shows chunks)."""
    out: dict = {}
    with open(Path(cfg["paths"]["index"]) / "store.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") == "chunk":
                out.setdefault(r["doc_id"], []).append((r["chunk_id"], re.sub(r"\s+", " ", r["text"]).strip()))
    return out


def locate(doc: str, quote: str, chunks: dict) -> tuple[list[str], list[str]]:
    """Chunk(s) containing the quote (apostrophes and punctuation ignored): the first chunk that holds it whole, else the
    first two adjacent chunks whose join holds it. -> (chunk ids, texts); ([], []) if not found."""
    from ..reasoning.verify import _key
    k = _key(quote)
    cs = chunks.get(doc, [])
    for cid, t in cs:
        if k in _key(t):
            return [cid], [t]
    for (c1, t1), (c2, t2) in zip(cs, cs[1:]):
        if k in _key(t1 + " " + t2):
            return [c1, c2], [t1, t2]
    return [], []


def load_claims(path: str, split: str, chunks: dict | None = None) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in rows:
        if r["split"] != split:
            continue
        docs = [e.split("::", 1)[0].strip() if "::" in e else "" for e in r["evidence_chunk_ids"]]
        ev = [e.split("::", 1)[1].strip() if "::" in e else e for e in r["evidence_chunk_ids"]]
        rec = {"id": r["id"], "claim": r["claim"], "evidence": ev, "label": r["label"], "chunk_ids": [], "chunks": [],
               "quote_chunk": []}
        if chunks is not None:
            for d, q in zip(docs, ev):
                ids, texts = locate(d, q, chunks)
                rec["quote_chunk"].append(" ".join(texts) or None)
                for i, t in zip(ids, texts):
                    if i not in rec["chunk_ids"]:
                        rec["chunk_ids"].append(i); rec["chunks"].append(t)
        out.append(rec)
    return out


# ---- metrics -------------------------------------------------------------------------------------------
def metrics(gold: list[str], pred: list[str]) -> dict:
    out = {}
    for l in LABELS:
        tp = sum(g == l and p == l for g, p in zip(gold, pred))
        fp = sum(g != l and p == l for g, p in zip(gold, pred))
        fn = sum(g == l and p != l for g, p in zip(gold, pred))
        pr, rc = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
        out[l] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}
    out["macro_f1"] = float(np.mean([out[l]["f1"] for l in LABELS]))
    out["accuracy"] = sum(g == p for g, p in zip(gold, pred)) / len(gold) if gold else 0.0
    gb, pb = [g == "supported" for g in gold], [p == "supported" for p in pred]
    tp = sum(g and p for g, p in zip(gb, pb)); fp = sum(p and not g for g, p in zip(gb, pb)); fn = sum(g and not p for g, p in zip(gb, pb))
    pr, rc = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
    out["supported_vs_not"] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}
    return out


def flat(m: dict) -> dict:
    f = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}
    for l in list(LABELS) + ["supported_vs_not"]:
        for k in ("precision", "recall", "f1"):
            f[f"{l}_{k}"] = m[l][k]
    return f


def bootstrap(gold: list[str], pred: list[str], n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    g, p = np.array(gold, dtype=object), np.array(pred, dtype=object)
    samples = []
    for _ in range(n):
        idx = rng.integers(0, len(g), len(g))
        samples.append(flat(metrics(list(g[idx]), list(p[idx]))))
    return {k: [float(np.percentile([s[k] for s in samples], 2.5)), float(np.percentile([s[k] for s in samples], 97.5))]
            for k in samples[0]}


def macro_f1(gold, pred) -> float:
    return metrics(gold, pred)["macro_f1"]


# ---- systems -------------------------------------------------------------------------------------------
def parse_self_check(text: str) -> str:
    t = text.strip().lower()
    for l in ("contradicted", "unsupported", "supported"):      # "unsupported" before "supported" (substring)
        if re.match(rf"\W*{l}", t):
            return l
    for l in ("contradict", "unsupported", "not supported", "supported", "yes", "no"):
        if l in t:
            return {"contradict": "contradicted", "not supported": "unsupported", "yes": "supported", "no": "unsupported"}.get(l, l)
    return "unsupported"


def self_check(claims: list[dict], llm_name: str, max_new_tokens: int, setting: str = "quote") -> tuple[list[str], list[str], float]:
    import time
    from .. import models
    preds, raws = [], []
    t0 = time.perf_counter()
    for c in claims:
        ev = "\n".join(f"- {e}" for e in (c["chunks"] if setting == "chunk" else c["evidence"]))
        out = models.chat(llm_name, SELF_CHECK, f"Evidence:\n{ev}\n\nClaim: {c['claim']}\n\nAnswer (one word):", max_new_tokens)
        raws.append(out); preds.append(parse_self_check(out))
    return preds, raws, (time.perf_counter() - t0) / max(1, len(claims))


def state_hash(cfg: dict) -> str:
    """Config parts and code the verdicts depend on; the test run must see the same hash as the freeze."""
    keys = {"verification": cfg["verification"], "numbers": cfg.get("numbers"), "models": cfg["models"],
            "terminology": cfg["terminology"], "contradictions_numbers": cfg["contradictions"]["numbers"],
            "nli": cfg["nlu"]["nli"]}
    code = "".join(Path(p).read_text(encoding="utf-8") for p in
                   ("src/nlpinv/reasoning/verify.py", "src/nlpinv/numbers.py", "src/nlpinv/eval/verifier_eval.py"))
    store = Path(cfg["paths"]["index"]) / "store.jsonl"          # chunk setting + corpus casing read the built store
    data = hashlib.sha256(store.read_bytes()).hexdigest() if store.exists() else "no-store"
    return hashlib.sha256((json.dumps(keys, sort_keys=True, default=str) + code + data).encode()).hexdigest()[:16]


SETTINGS = ("chunk", "quote")
PRIMARY = "chunk"


def thresholds_for(cfg: dict, system: str, setting: str = PRIMARY) -> Thresholds:
    if system == "full" and setting == PRIMARY:
        return Thresholds.from_cfg(cfg)
    t = cfg["verification"]["setting_thresholds"][setting][system]
    return Thresholds(float(t["support"]), float(t["contradict"]), float(t.get("contradict_numeric", 1.01)))


def items_for(claims: list[dict], setting: str, cfg: dict) -> list[tuple]:
    from ..reasoning.verify import chunk_item, quote_item
    if setting == "chunk":
        return [chunk_item(c["claim"], c["chunks"], cfg) for c in claims]
    return [quote_item(c["claim"], c["evidence"], c["quote_chunk"] or [None] * len(c["evidence"]), cfg) for c in claims]


def run_all(cfg: dict, split: str, tune_now: bool) -> dict:
    claims = load_claims(cfg["contradictions"]["pairs"]["verifier_claims"], split, chunk_texts(cfg))
    missing = [c["id"] for c in claims if not c["chunks"] or None in c["quote_chunk"]]
    out = {"split": split, "primary_setting": PRIMARY, "premise_context": int(cfg["verification"].get("premise_context", 0)),
           "quotes_not_located": missing, "settings": {}}
    for st in SETTINGS:
        out["settings"][st] = run_split(cfg, split, tune_now, st, claims)
    return out


def run_split(cfg: dict, split: str, tune_now: bool, setting: str, claims: list[dict]) -> dict:
    gold = [c["label"] for c in claims]
    v = Verifier(cfg)
    items = items_for(claims, setting, cfg)
    feats = v.features_batch(items)
    res = {"split": split, "setting": setting, "n": len(claims), "label_counts": {l: gold.count(l) for l in LABELS},
           "systems": {}, "per_claim": []}
    preds = {"nli_raw_argmax": [_argmax(f, "raw") for f in feats], "nli_norm_argmax": [_argmax(f, "norm") for f in feats]}
    tuned = {}
    for name, var in SYSTEM_VARIANTS.items():
        if tune_now:
            th, score = tune(v, feats, gold, var, macro_f1)
            tuned[name] = {"support": th.support, "contradict": th.contradict, "contradict_numeric": th.contradict_numeric,
                           "dev_macro_f1": round(score, 4)}
        else:
            th = thresholds_for(cfg, name, setting)
        preds[name] = [v.decide(f, th, var) for f in feats]
    sc = cfg["verification"]["self_check"]
    selfraw = {}
    for size, key in (("1.5B", "llm"), ("0.5B", "llm_small")):
        p, raw, sec = self_check(claims, cfg["models"][key], int(sc["max_new_tokens"]), setting)
        preds[f"llm_selfcheck_{size}"] = p
        selfraw[size] = raw
        res.setdefault("self_check_seconds_per_claim", {})[size] = round(sec, 3)
        from .. import models
        models.release_llm()
    for name, p in preds.items():
        res["systems"][name] = {"metrics": metrics(gold, p),
                                "confusion": {g: {q: sum(1 for a, b in zip(gold, p) if a == g and b == q) for q in LABELS} for g in LABELS}}
    for i, c in enumerate(claims):
        f = feats[i]
        res["per_claim"].append({"id": c["id"], "gold": c["label"], "chunk_ids": c["chunk_ids"], "premises": items[i][1],
                                 **{k: preds[k][i] for k in preds},
                                 "entail_norm": round(f["entail_norm"], 4), "contra_norm": round(f["contra_norm"], 4),
                                 "entail_raw": round(f["entail_raw"], 4), "contra_raw": round(f["contra_raw"], 4),
                                 "numbers": f["numbers"]["items"], "grounding_missing": f["grounding"]["missing"],
                                 "self_check_raw": {s: selfraw[s][i] for s in selfraw}})
    if tune_now:
        res["tuned_thresholds"] = tuned
    return res


def _argmax(f: dict, mode: str) -> str:
    return {"entailment": "supported", "neutral": "unsupported", "contradiction": "contradicted"}[f[f"argmax_{mode}"]]


def write_md_all(out: dict, path: Path, title: str, cis: dict | None = None) -> None:
    parts = [f"# {title}", "", f"Primary setting: **{out['primary_setting']}** (evidence = the chunk(s) holding each quote); "
             f"the quote setting is reported too. Premise context (previous sentences): {out['premise_context']}. "
             f"Quotes not located in a chunk: {out['quotes_not_located'] or 'none'}.", ""]
    for st, res in out["settings"].items():
        tmp = path.with_suffix(f".{st}.tmp")
        write_md(res, tmp, f"Setting: {st}" + (" (primary)" if st == out["primary_setting"] else ""), (cis or {}).get(st))
        parts.append(tmp.read_text(encoding="utf-8").replace("# Setting", "## Setting"))
        tmp.unlink()
    path.write_text("\n".join(parts), encoding="utf-8")


def write_md(res: dict, path: Path, title: str, ci: dict | None = None) -> None:
    lines = [f"# {title}", "", f"Split `{res['split']}`: {res['n']} claims {res['label_counts']}.", "",
             "| system | macro-F1 | accuracy | supported P / R / F1 | unsupported F1 | contradicted F1 | supported-vs-not P / R / F1 |",
             "|---|---|---|---|---|---|---|"]
    for name, s in res["systems"].items():
        m = s["metrics"]
        cell = lambda k, v: f"{v:.2f}" + (f" [{ci[name][k][0]:.2f}, {ci[name][k][1]:.2f}]" if ci else "")
        lines.append(f"| {name} | {cell('macro_f1', m['macro_f1'])} | {cell('accuracy', m['accuracy'])} | "
                     f"{m['supported']['precision']:.2f} / {m['supported']['recall']:.2f} / {m['supported']['f1']:.2f} | "
                     f"{m['unsupported']['f1']:.2f} | {m['contradicted']['f1']:.2f} | "
                     f"{m['supported_vs_not']['precision']:.2f} / {m['supported_vs_not']['recall']:.2f} / {m['supported_vs_not']['f1']:.2f} |")
    if "tuned_thresholds" in res:
        lines += ["", "Thresholds tuned on this split (grid in config verification.tuning):", ""]
        lines += [f"- {k}: {v}" for k, v in res["tuned_thresholds"].items()]
    if "self_check_seconds_per_claim" in res:
        lines += ["", f"LLM self-check seconds per claim: {res['self_check_seconds_per_claim']}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def yaml_snippet(out: dict) -> str:
    """The tuned thresholds as config lines (copied into config.yaml by hand, with the dev scores as comments)."""
    t = {st: out["settings"][st]["tuned_thresholds"] for st in out["settings"]}
    f = lambda d: "{" + ", ".join(f"{k}: {d[k]}" for k in ("support", "contradict", "contradict_numeric")) + "}"
    lines = [f"thresholds (chunk/full): {f(t['chunk']['full'])}   # dev macro-F1 {t['chunk']['full']['dev_macro_f1']}"]
    for st in t:
        for name, d in t[st].items():
            if not (st == "chunk" and name == "full"):
                lines.append(f"{st}.{name}: {f(d)}   # dev macro-F1 {d['dev_macro_f1']}")
    return "\n".join(lines)


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tune", action="store_true", help="dev split: tune both settings, report")
    g.add_argument("--dev", action="store_true", help="dev split with the thresholds in config (no tuning); writes the freeze file")
    g.add_argument("--final-test", action="store_true", help="test split, once, frozen config only")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--tag", default="", help="dev runs only: suffix for the output files (experiments)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    R.mkdir(parents=True, exist_ok=True)
    if a.tune or a.dev:
        out = run_all(cfg, "dev", tune_now=a.tune)
        name = "verifier_dev" + (f"_{a.tag}" if a.tag else "")
        (R / f"{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        write_md_all(out, R / f"{name}.md", "Verifier on the DEV split of eval/verifier_claims.jsonl (tuning data: a fit, not a held-out result)")
        if a.dev and not a.tag:
            FREEZE.write_text(json.dumps({"state_hash": state_hash(cfg), "note": "config + code the test run must match"}, indent=1), encoding="utf-8")
        for st, res in out["settings"].items():
            print(st, json.dumps({k: round(v["metrics"]["macro_f1"], 3) for k, v in res["systems"].items()}))
        if a.tune:
            print(yaml_snippet(out))
        return
    # --final-test
    if not FREEZE.exists():
        raise SystemExit("no freeze file: run --dev with the final config first")
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))["state_hash"]
    if state_hash(cfg) != frozen:
        raise SystemExit(f"config/code changed since the freeze ({state_hash(cfg)} != {frozen}): refusing to run the test split")
    if (R / "verifier.json").exists():
        raise SystemExit("reports/results/verifier.json exists: the test split is run once")
    out = run_all(cfg, "test", tune_now=False)
    bc = cfg["verification"]["bootstrap"]
    cis = {}
    for st, res in out["settings"].items():
        gold = [c["gold"] for c in res["per_claim"]]
        cis[st] = {name: bootstrap(gold, [c[name] for c in res["per_claim"]], int(bc["n"]), int(bc["seed"])) for name in res["systems"]}
        res["bootstrap95"] = cis[st]
    out["state_hash"] = frozen
    (R / "verifier.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    with open(R / "verifier.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["setting", "system", "metric", "value", "ci95_low", "ci95_high"])
        for st, res in out["settings"].items():
            for name, sres in res["systems"].items():
                for k, v in flat(sres["metrics"]).items():
                    w.writerow([st, name, k, round(v, 4), round(cis[st][name][k][0], 4), round(cis[st][name][k][1], 4)])
    write_md_all(out, R / "verifier.md", "Verifier on the TEST split of eval/verifier_claims.jsonl (run once, frozen config)", cis)
    for st, res in out["settings"].items():
        print(st, json.dumps({k: round(v["metrics"]["macro_f1"], 3) for k, v in res["systems"].items()}))


if __name__ == "__main__":
    main()
