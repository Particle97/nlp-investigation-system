"""T09 accuracy on the labelled dev claim pairs (data/labels/conflict_pairs_dev.jsonl) against an NLI-only baseline.

  python -m nlpinv.eval.contradiction_eval [--out reports/results/contradictions_dev.json] [--no-nli]

Classifier: reasoning.contradictions.classify on the two atomic claims (the pair's quantity in its own sentence); its NLI score
is computed on the unit-normalised sentences and is reported, not used to decide.
Baseline (the same NLI model, same fixed threshold, no rules): both directions on the RAW sentences; contradiction >= threshold
-> "genuine", otherwise the most frequent explained label of the pair file (it cannot tell the explained kinds apart).
The pair file is the only labelled set, so rule changes made while looking at it are not held-out evidence: the report
records the pair ids and which labels were seen before labelling (cp01, cp13: outside the blind count).
No threshold is tuned: contradictions.nli.threshold is fixed at 0.5. eval/test.jsonl is not read.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ..nlu.overlap import read_jsonl
from ..reasoning.contradictions import KINDS, Contradictions, classify
from ..reasoning.normalize import claims_in_chunk, to_chunk


def claim_of(side: dict, corpus, cfg: dict):
    i = corpus.id2row[side["chunk_id"]]
    for c in claims_in_chunk(to_chunk(corpus.raw[i]), corpus.docs.get(corpus.doc_ids[i]), cfg):
        if c.q_span[0] == side["focus_span"][0]:
            return c
    raise ValueError(f"no claim at {side['chunk_id']}[{side['focus_span']}]")


def prf(gold: list[str], pred: list[str], pos: str = "genuine") -> dict:
    tp = sum(g == pos and p == pos for g, p in zip(gold, pred))
    fp = sum(g != pos and p == pos for g, p in zip(gold, pred))
    fn = sum(g == pos and p != pos for g, p in zip(gold, pred))
    pr, rc = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0,
            "tp": tp, "fp": fp, "fn": fn,
            "accuracy_genuine_vs_explained": round(sum((g == pos) == (p == pos) for g, p in zip(gold, pred)) / len(gold), 3)}


def evaluate(cfg: dict, corpus, pairs: list[dict], nli=None, outside_blind: tuple[str, ...] = ("cp01", "cp13")) -> dict:
    eng = Contradictions(cfg, nli=nli)
    gold = [p["kind"] for p in pairs]
    claims = [(claim_of(p["a"], corpus, cfg), claim_of(p["b"], corpus, cfg)) for p in pairs]
    pred = [classify(a, b, cfg, eng.regions)["kind"] or "none" for a, b in claims]
    th = float(cfg["contradictions"]["nli"]["threshold"])
    nli_norm = eng.nli_scores(claims) if nli is not False else [None] * len(pairs)
    raw = eng.nli_scores_text([(p["a"]["sentence"], p["b"]["sentence"]) for p in pairs]) if nli is not False else None
    explained = Counter(g for g in gold if g in KINDS and g != "genuine")
    fallback = max(KINDS[1:], key=lambda k: (explained[k], -KINDS.index(k)))
    base = None
    if raw is not None:
        base = ["genuine" if r["contradiction"] >= th else fallback for r in raw]
    rows = []
    for i, p in enumerate(pairs):
        r = classify(*claims[i], cfg, eng.regions)
        rows.append({"id": p["id"], "gold": gold[i], "pred": pred[i], "ok": pred[i] == gold[i], "reason": r["reason"],
                     "values": [claims[i][0].raw, claims[i][1].raw], "chunks": [p["a"]["chunk_id"], p["b"]["chunk_id"]],
                     "nli_contradiction_normalised": (nli_norm[i] or {}).get("contradiction"),
                     "nli_contradiction_raw": raw[i]["contradiction"] if raw else None,
                     "baseline": base[i] if base else None})
    acc = lambda g, q: round(sum(x == y for x, y in zip(g, q)) / len(g), 3) if g else None
    sub = [i for i, p in enumerate(pairs) if p["id"] not in outside_blind]
    out = {"n_pairs": len(pairs), "gold_counts": dict(Counter(gold)), "nli_threshold": th, "baseline_fallback_label": fallback,
           "classifier": {"accuracy_5way": acc(gold, pred), "genuine": prf(gold, pred),
                          "accuracy_5way_excluding_seen": acc([gold[i] for i in sub], [pred[i] for i in sub]),
                          "confusion": {g: dict(Counter(pred[i] for i in range(len(pairs)) if gold[i] == g)) for g in sorted(set(gold))}},
           "nli_only_baseline": None if base is None else {
               "accuracy_5way": acc(gold, base), "genuine": prf(gold, base),
               "accuracy_5way_excluding_seen": acc([gold[i] for i in sub], [base[i] for i in sub])},
           "excluded_from_second_count": list(outside_blind), "pairs": rows}
    return out


def ablations(cfg: dict, corpus, pairs: list[dict]) -> dict:
    """Rule-classifier accuracy on the labelled pairs with one component removed (no NLI involved; the pair file is the only
    labelled set, so these are dev-set comparisons, not held-out results)."""
    import copy

    def variant(mut=None, chunk_period=False):
        c = copy.deepcopy(cfg)
        if mut:
            mut(c["contradictions"], c)
        eng = Contradictions(c, nli=False)
        pred = []
        for p in pairs:
            a, b = claim_of(p["a"], corpus, c), claim_of(p["b"], corpus, c)
            if chunk_period:                       # the old way: one period per chunk instead of the claim's own sentence
                for cl in (a, b):
                    cp = corpus.raw[corpus.id2row[cl.chunk_id]].get("period")
                    cl.period = ({"start": [int(cp[:4]), None], "end": [int(cp[:4]), None], "text": cp, "src": "chunk"}
                                 if cp and cp[:4].isdigit() else None)
            pred.append(classify(a, b, c, eng.regions)["kind"] or "none")
        gold = [p["kind"] for p in pairs]
        return {"accuracy_5way": round(sum(g == q for g, q in zip(gold, pred)) / len(gold), 3),
                "wrong": [p["id"] for p, g, q in zip(pairs, gold, pred) if g != q]}

    def no_year_rules(cc, _):
        cc["claim_period"].update(point_anchors=[], status_cues=[], start_cues=[], ignore_after=[], anchor_months={}, deictic=[],
                                  relative_years={})
    return {"full": variant(),
            "claim_year_rules_off (no mid-/by/since/price-base rules, no present-tense or 'last year' reading)": variant(no_year_rules),
            "chunk.period instead of the claim's own sentence": variant(chunk_period=True),
            "no region nesting (EU stays a sibling of Europe)": variant(lambda cc, _: cc.update(regions={})),
            "no synonym map": variant(lambda cc, c: c["terminology"].update(synonyms=[])),
            "no scope qualifier groups": variant(lambda cc, _: cc.update(scope_groups={}))}


def to_markdown(r: dict) -> str:
    c, b = r["classifier"], r["nli_only_baseline"]
    L = [f"# T09 difference-kind accuracy on the labelled dev pairs ({r['n_pairs']} pairs)", "",
         f"Gold counts: {r['gold_counts']}. NLI threshold {r['nli_threshold']} (fixed). Pairs {r['excluded_from_second_count']} were "
         "seen by the author before labelling and are left out of the second figure.", "",
         "**How to read these numbers.** The first run of this script on these 20 pairs scored 0.75 before any rule change "
         "(`contradictions_dev_first_run.json`). The rules were then changed in general ways while looking at the errors, giving the "
         "figure below on the *same* 20 dev pairs: a dev fit, **not a held-out score**. Only 3 of the 20 pairs are genuine, so the "
         "genuine precision/recall rest on 3 examples. Known failure: cp08 (1,500 MW vs 1.5 GW), because T04 tagged \"The\" instead "
         "of \"The Netherlands\", so the two subjects look different.", "",
         "| | 5-way accuracy | without seen pairs | genuine P / R / F1 | genuine-vs-explained accuracy |", "|---|---|---|---|---|",
         f"| rule classifier | {c['accuracy_5way']} | {c['accuracy_5way_excluding_seen']} | {c['genuine']['precision']} / "
         f"{c['genuine']['recall']} / {c['genuine']['f1']} | {c['genuine']['accuracy_genuine_vs_explained']} |"]
    if b:
        L.append(f"| NLI-only baseline (else `{r['baseline_fallback_label']}`) | {b['accuracy_5way']} | {b['accuracy_5way_excluding_seen']} | "
                 f"{b['genuine']['precision']} / {b['genuine']['recall']} / {b['genuine']['f1']} | {b['genuine']['accuracy_genuine_vs_explained']} |")
    L += ["", "| pair | gold | predicted | NLI-only | NLI p (raw / normalised) | values | reason |", "|---|---|---|---|---|---|---|"]
    for p in r["pairs"]:
        L.append(f"| {p['id']} | {p['gold']} | {p['pred']}{'' if p['ok'] else ' ✗'} | {p['baseline']} | "
                 f"{p['nli_contradiction_raw']} / {p['nli_contradiction_normalised']} | {p['values'][0]} vs {p['values'][1]} | {p['reason']} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    from ..ingest.build import load_config
    from ..ingest.store import Store
    from ..retrieval.base import Corpus
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="reports/results/contradictions_dev.json")
    ap.add_argument("--no-nli", action="store_true")
    ap.add_argument("--ablate", action="store_true", help="also write the ablations (reports/results/contradictions_ablations.json)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    corpus = Corpus.from_store(Store(Path(cfg["paths"]["index"]) / "store.jsonl"), cfg)
    pairs = [p for p in read_jsonl(cfg["contradictions"]["pairs"]["file"])]
    res = evaluate(cfg, corpus, pairs, nli=False if a.no_nli else None)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))
    if a.ablate:
        ab = ablations(cfg, corpus, pairs)
        out.with_name("contradictions_ablations.json").write_text(json.dumps(ab, indent=1, ensure_ascii=False), encoding="utf-8")
        print("\nAblations (5-way accuracy on the 20 labelled pairs):")
        for k, v in ab.items():
            print(f"- {k}: {v['accuracy_5way']}  wrong: {v['wrong']}")


if __name__ == "__main__":
    main()
