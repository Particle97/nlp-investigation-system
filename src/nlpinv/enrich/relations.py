"""Relation triples (head, rel, tail) -> Chunk.relations, from entities + a spaCy parse, sentence by sentence.

Vocabulary is fixed in `config.yaml` (`enrich.relations.vocabulary`): owns, operates, develops, connected_to, located_in, capacity.
T05's graph retriever and T06's relational-query rule depend on these exact names.

  owns / operates / develops   ORG -> PROJECT via spaCy DependencyMatcher: active ("Orsted operates X"), passive ("X is
                               operated by Orsted") and participle ("X, owned by Orsted"); lemma sets in VERBS below
  located_in                   PROJECT -> GPE: a locative preposition (in / off / near / offshore ...) between them
  capacity                     PROJECT -> power QUANTITY, adjacent ("the 132-megawatt South Fork Wind Farm", "Vineyard
                               Wind 1 (800 MW)"); GPE/ORG -> QUANTITY only if the words between them contain "capacity"/"installed"
  connected_to                 PROJECT -> ORG/GPE/PROJECT with "connected/linked to|with" between them

Heads and tails are the entities' canonical `norm` strings. Every triple also carries head_label, tail_label, sent_start /
sent_end (char offsets of its sentence in chunk.text) and `via` ("dep" or "regex"); capacity tails add tail_value/tail_unit
in MW. Entities must come from enrich.ner (they carry char offsets). Precision is checked by hand on a small sample, see
reports/results/relations_dev.json (`python -m nlpinv.enrich.relations --eval`; precision only, hand-judged).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REL_VERSION = 6  # 6 (T10): only power/energy quantities block adjacency. Bump when patterns change (part of the enrichment cache key)

VERBS = {"own": "owns", "operate": "operates", "run": "operates", "manage": "operates",
         "develop": "develops", "build": "develops", "construct": "develops"}
_LOC = re.compile(r"\b(?:in|off|near|offshore\s+of|within)\b", re.I)
_CONN = re.compile(r"\b(?:inter)?(?:connect(?:ed|s|ing)?|link(?:ed|s|ing)?)\s+(?:to|with)\b", re.I)
_CAP = re.compile(r"\bcapacity\b", re.I)
_DELTA = re.compile(r"\b(?:new|add(?:ed|itions?)?|increas\w*|decreas\w*|growth|grew|expan\w*|change|up by|down by)\b", re.I)  # a change, not a level
_ATTACHED = re.compile(r"^\s*(?:\(?(?!and\b|or\b|the\b)[A-Za-z]{1,3}\)?)?\s*$")  # "", "(MW)": a quantity glued to the project that follows
_BREAK = re.compile(r"[;:]|\.\s")  # clause breaks that stop a regex relation
_ENT_LABELS = {"PROJECT", "ORG", "GPE"}


def _tabular(s: str) -> bool:
    """Table rows / figure data: many numeric tokens, so a quantity's owner cannot be told from adjacency."""
    toks = s.split()
    return len(toks) >= 8 and sum(any(ch.isdigit() for ch in w) for w in toks) / len(toks) > 0.3


def _n_words(s: str) -> int:
    return len(re.findall(r"\w+", s))


def _tok_ent(ents: list[dict], lo: int, hi: int, labels: set[str]) -> list[dict]:
    """Entities with the given labels whose span lies inside [lo, hi)."""
    return [e for e in ents if e["label"] in labels and e["start"] is not None and lo <= e["start"] and e["end"] <= hi]


def _triple(h: dict, rel: str, t: dict, sent: tuple[int, int], via: str) -> dict:
    out = {"head": h["norm"], "rel": rel, "tail": t["norm"], "head_label": h["label"], "tail_label": t["label"],
           "sent_start": sent[0], "sent_end": sent[1], "via": via}
    if t["label"] == "QUANTITY":
        out["tail_value"], out["tail_unit"] = t["norm_value"], t["norm_unit"]
    return out


# ---------- dependency patterns ----------
_MATCHERS: dict[int, object] = {}


def _matcher(vocab):
    m = _MATCHERS.get(id(vocab))
    if m is not None:
        return m
    from spacy.matcher import DependencyMatcher
    verb = {"RIGHT_ID": "v", "RIGHT_ATTRS": {"LEMMA": {"IN": list(VERBS)}, "POS": "VERB"}}
    m = DependencyMatcher(vocab)
    m.add("active", [[verb, {"LEFT_ID": "v", "REL_OP": ">", "RIGHT_ID": "a", "RIGHT_ATTRS": {"DEP": "nsubj"}}]])
    m.add("passive", [[verb,
                       {"LEFT_ID": "v", "REL_OP": ">", "RIGHT_ID": "b", "RIGHT_ATTRS": {"DEP": "nsubjpass"}},
                       {"LEFT_ID": "v", "REL_OP": ">", "RIGHT_ID": "ag", "RIGHT_ATTRS": {"DEP": "agent"}},
                       {"LEFT_ID": "ag", "REL_OP": ">", "RIGHT_ID": "a", "RIGHT_ATTRS": {"DEP": "pobj"}}]])
    m.add("participle", [[{"RIGHT_ID": "b", "RIGHT_ATTRS": {"POS": {"IN": ["NOUN", "PROPN"]}}},
                          {"LEFT_ID": "b", "REL_OP": ">", "RIGHT_ID": "v",
                           "RIGHT_ATTRS": {"LEMMA": {"IN": list(VERBS)}, "DEP": "acl"}},
                          {"LEFT_ID": "v", "REL_OP": ">", "RIGHT_ID": "ag", "RIGHT_ATTRS": {"DEP": "agent"}},
                          {"LEFT_ID": "ag", "REL_OP": ">", "RIGHT_ID": "a", "RIGHT_ATTRS": {"DEP": "pobj"}}]])
    _MATCHERS[id(vocab)] = m
    return m


def _phrase_ents(tok, ents: list[dict], label: str, with_conj: bool) -> list[dict]:
    """`label` entities inside tok's subtree. with_conj=False drops coordinated branches ("A (owned by X) and B (...)":
    X owns A, not B); subjects/agents keep them ("Orsted and Eversource")."""
    skip: set[int] = set()
    if not with_conj:
        for t in tok.subtree:
            if t.dep_ == "conj" and t.i != tok.i:
                skip.update(x.i for x in t.subtree)
    pos = [(x.idx, x.idx + len(x.text)) for x in tok.subtree if x.i not in skip]
    return [e for e in ents if e["label"] == label and any(lo <= e["start"] < hi for lo, hi in pos)]


def dep_relations(doc, ents: list[dict]) -> list[dict]:
    out = []
    order = {"active": ["v", "a"], "passive": ["v", "b", "ag", "a"], "participle": ["b", "v", "ag", "a"]}
    for mid, ids in _matcher(doc.vocab)(doc):  # token ids come back in pattern-node order
        kind = doc.vocab.strings[mid]
        tk = dict(zip(order[kind], (doc[i] for i in ids)))
        v = tk["v"]
        rel = VERBS[v.lemma_]
        span = (v.sent.start_char, v.sent.end_char)
        orgs = _phrase_ents(tk["a"], ents, "ORG", True)
        if kind == "active":
            objs = [c for c in v.children if c.dep_ in ("dobj", "obj")]
            projs = [e for o in objs for e in _phrase_ents(o, ents, "PROJECT", False)]
            if not projs:  # "Dominion Energy built the first monopile at the CVOW project": nearest project after the verb
                taken = {e["start"] for e in orgs}
                after = [e for e in _phrase_ents(v, ents, "PROJECT", False) if e["start"] >= v.idx and e["start"] not in taken]
                projs = sorted(after, key=lambda e: e["start"])[:1]
        else:
            projs = _phrase_ents(tk["b"], ents, "PROJECT", False)
        for org in orgs:
            for proj in projs:
                out.append(_triple(org, rel, proj, span, "dep"))
    return out


# ---------- gap patterns ----------
def regex_relations(text: str, ents: list[dict], max_gap: int, sents: list[tuple[int, int]]) -> list[dict]:
    out, cap = [], {}  # cap: quantity start -> (gap length, triple); a quantity belongs to its nearest head only
    for lo, hi in sents:
        es = sorted([e for e in ents if e.get("start") is not None and lo <= e["start"] and e["end"] <= hi],
                    key=lambda e: e["start"])
        for i, a in enumerate(es):
            for j in range(i + 1, len(es)):
                b = es[j]
                gap = text[a["end"]:b["start"]]
                if _n_words(gap) > max_gap or _BREAK.search(gap):
                    break
                if any(e["label"] in _ENT_LABELS or (e["label"] == "QUANTITY" and e.get("kind") in ("power", "energy"))
                       for e in es[i + 1:j]):   # T10: only power/energy values block (as before the shared parser); a count
                                                # such as the "2 projects" of "Ocean Wind 1 and 2 projects" does not
                    break  # something else sits between them: not adjacent
                sent, la, lb = (lo, hi), a["label"], b["label"]
                if la == "PROJECT" and lb == "GPE" and _LOC.search(gap):
                    out.append(_triple(a, "located_in", b, sent, "regex"))
                elif la == "PROJECT" and lb in ("ORG", "GPE", "PROJECT") and _CONN.search(gap):
                    out.append(_triple(a, "connected_to", b, sent, "regex"))
                    continue
                head = qty = None
                if _tabular(text[lo:hi]):
                    continue
                if lb == "QUANTITY" and b.get("kind") == "power" and (
                        la == "PROJECT" or (la in ("GPE", "ORG") and _CAP.search(gap) and not _DELTA.search(gap))):
                    head, qty = a, b
                    if la != "PROJECT":
                        # "Hornsea 2 is 89 km from the Yorkshire coast and has a capacity of 1320 MW": a project earlier in the
                        # sentence is the subject of "has a capacity". A place or company never takes it then.
                        prev = [e for e in es[:i] if e["label"] == "PROJECT"]
                        if prev:
                            head = prev[-1] if _HAS.search(gap) else None
                elif la == "QUANTITY" and a.get("kind") == "power" and lb == "PROJECT" and _ATTACHED.match(gap):
                    head, qty = b, a  # "the 132-megawatt South Fork Wind Farm"
                if head is not None:
                    d = len(gap)
                    if qty["start"] not in cap or d < cap[qty["start"]][0]:
                        cap[qty["start"]] = (d, _triple(head, "capacity", qty, sent, "regex"))
    return out + [t for _, t in cap.values()]


_HAS = re.compile(r"\b(has|have|had|with)\b", re.I)
_ROLE = re.compile(r"\b(developer|owner|operator)s?\s+$", re.I)
_ROLE_REL = {"developer": "develops", "owner": "owns", "operator": "operates"}
_JOIN = re.compile(r"^\s*(?:,|&|and|,\s*and)\s*$", re.I)


def role_relations(text: str, ents: list[dict], sents: list[tuple[int, int]]) -> list[dict]:
    """"developers Orsted and Eversource started ... Revolution Wind": an ORG introduced by developer/owner/operator is
    linked to the nearest PROJECT after it in the same sentence (else the nearest before it)."""
    out = []
    for lo, hi in sents:
        es = sorted([e for e in ents if e.get("start") is not None and lo <= e["start"] and e["end"] <= hi],
                    key=lambda e: e["start"])
        role, prev_end = None, None  # role carried across "A and B"
        for i, e in enumerate(es):
            if e["label"] != "ORG":
                continue
            m = _ROLE.search(text[max(lo, e["start"] - 24):e["start"]])
            if m:
                role = _ROLE_REL[m.group(1).lower()]
            elif role and prev_end is not None and _JOIN.match(text[prev_end:e["start"]]):
                pass  # keeps the role of the previous ORG in the list
            else:
                role = None
            prev_end = e["end"]
            if role:
                nxt = next((p for p in es[i + 1:] if p["label"] == "PROJECT"), None) \
                    or next((p for p in reversed(es[:i]) if p["label"] == "PROJECT"), None)  # else the nearest earlier one
                if nxt is not None:
                    out.append(_triple(e, role, nxt, (lo, hi), "role"))
    return out


def extract_relations(doc, ents: list[dict], cfg: dict) -> list[dict]:
    """doc: spaCy Doc of chunk.text; ents: entities with offsets from enrich.ner. Deduplicated, vocabulary-checked."""
    ents = [e for e in ents if e.get("start") is not None]
    if not any(e["label"] in ("PROJECT", "ORG", "GPE") for e in ents):
        return []
    rc = cfg["enrich"]["relations"]
    sents = [(s.start_char, s.end_char) for s in doc.sents]
    trip = dep_relations(doc, ents) + role_relations(doc.text, ents, sents) \
        + regex_relations(doc.text, ents, rc["max_gap_words"], sents)
    seen, out = set(), []
    for t in trip:
        k = (t["head"], t["rel"], t["tail"], t["sent_start"])
        if t["rel"] in rc["vocabulary"] and k not in seen:
            seen.add(k)
            out.append(t)
    return out


def worth_parsing(ents: list[dict]) -> bool:
    """Cheap pre-filter so the parser only runs on chunks that can yield a triple."""
    labs = {e["label"] for e in ents}
    return "PROJECT" in labs or ("QUANTITY" in labs and bool(labs & {"GPE", "ORG"}))


def extract_batch(texts: list[str], ents_list: list[list[dict]], cfg: dict) -> list[list[dict]]:
    from ..models import get_spacy
    nlp = get_spacy(cfg["models"]["spacy"], parser=True)
    todo = [i for i, e in enumerate(ents_list) if worth_parsing(e)]
    out: list[list[dict]] = [[] for _ in texts]
    for i, doc in zip(todo, nlp.pipe([texts[i] for i in todo], batch_size=32)):
        out[i] = extract_relations(doc, ents_list[i], cfg)
    return out


def rules_hash(cfg: dict) -> str:
    rc = cfg["enrich"]["relations"]
    blob = json.dumps({"v": REL_VERSION, "spacy": cfg["models"]["spacy"], "rc": rc, "verbs": VERBS}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(c - h, 3), round(c + h, 3)


def evaluate(path: str | Path = "data/labels/relations_dev.jsonl", out_dir: str | Path = "reports/results",
             cfg_index: str | Path | None = "data/index") -> dict:
    """Precision of extracted triples as judged by hand (data/labels/relations_dev.jsonl). Recall is not measured.
    Sample A was used to find bugs (rel_version 3); sample B is a fresh random draw judged after the fixes (rel_version 4)."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    res = {"measures": "precision of extracted triples (hand-judged against their sentence); recall not measured", "samples": {}}
    for s in sorted({r["sample"] for r in rows}):
        rs = [r for r in rows if r["sample"] == s]
        k = sum(r["correct"] for r in rs)
        per = {}
        for rel in sorted({r["rel"] for r in rs}):
            sub = [r for r in rs if r["rel"] == rel]
            per[rel] = {"n": len(sub), "correct": sum(r["correct"] for r in sub)}
        res["samples"][s] = {"rel_version": rs[0]["rel_version"], "n": len(rs), "correct": k, "precision": round(k / len(rs), 3),
                             "wilson95": wilson(k, len(rs)), "per_relation": per,
                             "errors": [r["note"] for r in rs if not r["correct"]]}
    # Every triple the current rules produce (REL_VERSION) was judged in A, B or C: sample C is all triples that were still
    # unjudged after the rule fixes, so this is an exhaustive count for the current version, not an estimate. (Exact copy P16 excluded.)
    judged = {}
    for r in rows:  # later samples override earlier ones for the same triple
        judged[(r["chunk_id"], r["head"], r["rel"], r["tail"])] = r["correct"]
    store = Path(cfg_index) / "store.jsonl" if cfg_index else None
    if store and store.exists():
        cur = []
        for line in open(store, encoding="utf-8"):
            rec = json.loads(line)
            if rec.get("type") == "chunk" and rec.get("relations") and rec["doc_id"] != "P16":
                cur += [(rec["chunk_id"], t["head"], t["rel"], t["tail"]) for t in rec["relations"]]
        known = [judged[k] for k in cur if k in judged]
        res["current_version"] = {"rel_version": REL_VERSION, "triples": len(cur), "judged": len(known), "correct": sum(known),
                                  "precision_of_judged": round(sum(known) / max(1, len(known)), 3)}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "relations_dev.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main(argv=None):
    from ..ingest.build import load_config
    from collections import Counter
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--eval", action="store_true", help="precision from data/labels/relations_dev.jsonl -> reports/results/relations_dev.json")
    ap.add_argument("--show", type=int, default=0, help="print the first N stored triples")
    a = ap.parse_args(argv)
    if a.eval:
        res = evaluate()
        for s, v in res["samples"].items():
            print(f"sample {s} (rel_version {v['rel_version']}): {v['correct']}/{v['n']} correct, precision {v['precision']:.3f}, 95% CI {v['wilson95']}")
        if "current_version" in res:
            print("current rules, all triples in the store:", res["current_version"])
    if a.show:
        cfg = load_config(a.config)
        rows = [json.loads(line) for line in open(Path(cfg["paths"]["index"]) / "store.jsonl", encoding="utf-8")]
        rows = [r for r in rows if r["type"] == "chunk" and r.get("relations")]
        print(len(rows), "chunks with relations;", dict(Counter(t["rel"] for r in rows for t in r["relations"])))
        for r in rows[:a.show]:
            for t in r["relations"]:
                print(r["chunk_id"], "|", t["head"], t["rel"], t["tail"], "|", t["via"])


if __name__ == "__main__":
    main()
