"""Entity / relation diff between two store.jsonl snapshots (T10 number-parser before/after).

  python scripts/compare_enrichment.py <before store.jsonl> <after store.jsonl> --out reports/results/enrichment_numparser_diff.json
Counts by label and QUANTITY kind, model entities (ORG/GPE/PER) lost or gained (a new rule span overrides an overlapping model
span), relation triples lost or gained, with examples.
"""
import argparse
import json
from collections import Counter


def load(p):
    out = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("type") == "chunk" and r.get("entities") is not None:
            out[r["chunk_id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before"); ap.add_argument("after"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    B, A = load(a.before), load(a.after)
    res = {}
    for name, S in (("before", B), ("after", A)):
        c = Counter(); k = Counter(); t = Counter()
        for r in S.values():
            for e in r.get("entities", []):
                c[e["label"]] += 1
                if e["label"] == "QUANTITY":
                    k[e.get("kind")] += 1
            for x in r.get("relations", []):
                t[x["rel"]] += 1
        res[name] = {"entities_by_label": dict(c), "quantity_kinds": dict(k), "relations": dict(t)}
    lost, gained, rl, rg = Counter(), Counter(), [], []
    ex_lost, ex_gained = [], []
    for cid in sorted(set(B) & set(A)):
        key = lambda e: (e["label"], e.get("start"), e.get("end"), e["text"])
        eb = {key(e) for e in B[cid]["entities"] if e["label"] in ("ORG", "GPE", "PER", "PROJECT")}
        ea = {key(e) for e in A[cid]["entities"] if e["label"] in ("ORG", "GPE", "PER", "PROJECT")}
        for e in eb - ea:
            lost[e[0]] += 1
            if len(ex_lost) < 25: ex_lost.append((cid, e[0], e[3]))
        for e in ea - eb:
            gained[e[0]] += 1
            if len(ex_gained) < 25: ex_gained.append((cid, e[0], e[3]))
        tk = lambda x: (x["head"], x["rel"], x["tail"])
        tb, ta = {tk(x) for x in B[cid].get("relations", [])}, {tk(x) for x in A[cid].get("relations", [])}
        rl += [(cid, *x) for x in sorted(tb - ta)]; rg += [(cid, *x) for x in sorted(ta - tb)]
    res["named_entities_lost"] = dict(lost); res["named_entities_gained"] = dict(gained)
    res["examples_lost"] = ex_lost; res["examples_gained"] = ex_gained
    res["relations_lost"] = rl; res["relations_gained"] = rg
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("examples")}, indent=1, ensure_ascii=False)[:4000])
    print("examples lost:", ex_lost[:12]); print("examples gained:", ex_gained[:12])


if __name__ == "__main__":
    main()
