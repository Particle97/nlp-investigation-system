"""T09 demos on dev queries (and any two claims): what the contradiction module reports for the evidence of a question.

  python -m nlpinv.eval.contradiction_demo --queries d012 d014 [--pair "P05#24|1,386 MW" "P11#40|1,386 GW"] [--no-nli]

Per dev query, two modes:
  gold        the chunks holding the query's gold evidence (eval.gold mapping of the dev evidence quotes)
  end-to-end  the chunks T08 multi-hop retrieval returns for the question (rule decomposition, no LLM)
`--pair` compares two named values of two chunks (a document pair), whatever the query. Only eval/dev.jsonl is read.
Writes reports/results/contradictions_demo.json (+ .md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..nlu.overlap import read_jsonl
from ..reasoning.contradictions import Contradictions, render, to_items
from ..reasoning.normalize import claims_in_chunk, to_chunk
from .gold import GoldMapper


def _chunks(corpus, ids: list[str]) -> list[dict]:
    return [corpus.raw[corpus.id2row[c]] for c in ids if c in corpus.id2row]


def _brief(res: dict) -> dict:
    out = {k: res[k] for k in ("n_claims", "n_pairs", "note", "uncertainty")}
    out["findings"] = [{"kind": f["kind"], "reason": f["reason"], "note": f["note"], "caveats": f.get("caveats"), "nli": f["nli"],
                        "values": [f["a"]["raw"], f["b"]["raw"]], "citations": [f["a"]["chunk_id"], f["b"]["chunk_id"]],
                        "periods": [(f["a"]["period"] or {}).get("text"), (f["b"]["period"] or {}).get("text")],
                        "sentences": [f["a"]["sentence"], f["b"]["sentence"]]} for f in res["findings"]]
    return out


def pair_demo(eng: Contradictions, corpus, spec_a: str, spec_b: str) -> dict:
    sides = []
    for spec in (spec_a, spec_b):
        cid, value = spec.split("|", 1)
        ch = corpus.raw[corpus.id2row[cid]]
        cs = claims_in_chunk(to_chunk(ch), corpus.docs.get(ch["doc_id"]), eng.cfg)
        sides.append(next(c for c in cs if c.raw == value))
    a, b = sides
    f = eng.finding(a, b, eng.nli_scores([(a, b)])[0])
    return {"pair": [spec_a, spec_b], "finding": None if f is None else _brief({"n_claims": 2, "n_pairs": 1, "note": None,
            "uncertainty": [], "findings": [f]})["findings"][0]}


def main(argv=None):
    from ..ingest.build import load_config
    from ..ingest.store import Store
    from ..retrieval.base import Corpus
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--queries", nargs="*", default=[])
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--dev", default="eval/dev.jsonl")
    ap.add_argument("--no-nli", action="store_true")
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="reports/results/contradictions_demo.json")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    corpus = Corpus.from_store(Store(Path(cfg["paths"]["index"]) / "store.jsonl"), cfg)
    eng = Contradictions(cfg, nli=False if a.no_nli else None)
    dev = {r["id"]: r for r in read_jsonl(a.dev)}
    gm = GoldMapper.from_corpus(corpus)
    mh = None
    out = {"queries": [], "pairs": []}
    for qid in a.queries:
        q = dev[qid]
        gold = sorted({c for it in q.get("evidence", []) for c in gm.map_item(it)["gold"]})
        entry = {"id": qid, "type": q.get("type"), "question": q["question"], "dev_note": q.get("notes"),
                 "gold": {"chunks": gold, **_brief(eng.run(q["question"], _chunks(corpus, gold), corpus.docs))}}
        if not a.no_e2e:
            if mh is None:
                from ..reasoning.multihop import MultiHop
                mh = MultiHop.load(cfg)
            ids = mh.run(q["question"], decomposer="rules").evidence
            entry["end_to_end"] = {"chunks": ids, **_brief(eng.run(q["question"], _chunks(corpus, ids), corpus.docs))}
        out["queries"].append(entry)
    for sa, sb in a.pair:
        out["pairs"].append(pair_demo(eng, corpus, sa, sb))
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    L = ["# T09 demos (dev queries and a document pair)", "",
         "Dev queries only. Rules were tuned on the 20 labelled dev pairs (0.75 first run, 0.95 after general fixes: a dev fit, not "
         "held-out; 3 genuine pairs) and the pairing thresholds were adjusted while looking at d012 and d014.", "",
         "**Known failure (d012 end-to-end):** `genuine` 79% (P06#9, the 2023 report) vs 87% (P05#6, the 2022 report) is a wrong "
         "label. The two shares belong to different years, but neither sentence names its year (it is in the preceding sentence of the "
         "chunk), so the periods are unknown and an unknown period never creates a difference. Not fixed.", ""]
    for e in out["queries"]:
        L += [f"## {e['id']} ({e['type']}): {e['question']}", f"Dev note: {e['dev_note']}", ""]
        for mode in ("gold", "end_to_end"):
            if mode not in e:
                continue
            m = e[mode]
            L.append(f"**{mode}** - chunks {m['chunks']}: {len(m['findings'])} finding(s); {m['n_claims']} claims, {m['n_pairs']} pairs.")
            for f in m["findings"][:4]:
                L.append(f"- `{f['kind']}` {f['values'][0]} ({f['citations'][0]}, {f['periods'][0]}) vs {f['values'][1]} ({f['citations'][1]}, "
                         f"{f['periods'][1]}): {f['reason']}" + (f" - NLI {f['nli']['contradiction']}" if f['nli'] else ""))
            if m["note"]:
                L.append(f"- {m['note']}")
            L.append("")
    for p_ in out["pairs"]:
        f = p_["finding"]
        L += [f"## pair {p_['pair'][0]} vs {p_['pair'][1]}", ""]
        if f:
            L += [f"`{f['kind']}`: {f['reason']}" + (f" - NLI contradiction {f['nli']['contradiction']}" if f['nli'] else ""),
                  f"- {f['citations'][0]}: {f['sentences'][0]}", f"- {f['citations'][1]}: {f['sentences'][1]}"]
            if f["note"]:
                L.append(f"- note: {f['note']}")
        else:
            L.append("no difference")
        L.append("")
    p.with_suffix(".md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
