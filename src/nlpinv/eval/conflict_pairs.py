"""Labelled claim pairs for T09 (dev documents only): mine unlabelled candidates, check them for test leakage, validate.

Source documents are read, never hard-coded: the documents cited by the `source_split` (dev) of the verifier claims file
(that file is split by document), minus any document that is a copy or an excerpt of a document of another split
(`duplicate_of` / `meta.near_duplicate_of` in the store, either direction).

Leakage (eval/test.jsonl and the verifier test split are read in-process only; output is counts and pair ids, never text)
  - chunks that hold a test evidence quote (test queries or verifier test split; eval.gold matching, excerpts elsewhere
    included) are never used;
  - a pair is rejected if either of its sentences overlaps a test question, a test answer or a verifier test claim under the
    nlu.overlap criteria (exact / content-token Jaccard / trigram containment of the shorter text; config nlu.overlap).

Mining is classifier-free: claims are (sentence, one T04 QUANTITY/PERCENT). Two claims from different source documents
form a candidate if their quantities are of the same kind (power / energy / percent) and are not written identically, and
either (1) their sentences share a named entity (T04 canonical norm) and enough content words, or (2) the two sentences
are worded alike (content-word Jaccard), whatever their entities. No kind is predicted here.
Pairs can also be picked by hand (`--pair`): a side is a chunk id and a value as T04 tagged it; its sentence is cut from the
chunk the same way. Every pair goes through the same validation and leakage check, and records how it was chosen (`via`).

  python -m nlpinv.eval.conflict_pairs mine [--out POOL.jsonl]       candidate pool (no labels), for picking pairs
  python -m nlpinv.eval.conflict_pairs select [POOL.jsonl] --ids pool003,pool017 --pair "H06#3|489 TWh" "P05#6|487 TWh"
                                      [--seed N]                     write the unlabelled pairs file (contradictions.pairs.file)
  python -m nlpinv.eval.conflict_pairs check [PAIRS.jsonl]           format + verbatim + source-document + leakage check
  python -m nlpinv.eval.conflict_pairs show [PAIRS.jsonl] [--labels]  print the pairs (dev text) as markdown, labels hidden
  python -m nlpinv.eval.conflict_pairs agree AUTHOR.csv AI.csv [--exclude cp01,cp13]
                                      author-vs-AI agreement on the pairs the author labelled (id,kind,note|reason columns)
  python -m nlpinv.eval.conflict_pairs finalize AUTHOR.csv AI.csv --blind cp02,.. [--author-set cp13=genuine]
                                      [--revise cp14=scope=NOTE] [--label-note cp18=TEXT] [--hold ID]   write the final labels (with provenance) into the pairs file
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from ..nlu.overlap import pair_scores, read_jsonl
from ..reasoning.multihop import sentences
from ..retrieval.bm25 import tokenize
from .gold import CHUNK_RE, QUOTE_RE, GoldMapper

NAMED = ("ORG", "GPE", "PROJECT", "PER")
NUMERIC = ("QUANTITY", "PERCENT")
KINDS = ("genuine", "period", "entity", "scope", "terminology")
LABEL_VALUES = KINDS + ("unclear",)


# ---- source documents ------------------------------------------------------------------------
def _doc_of_item(item: str) -> str | None:
    item = item.strip()
    m = CHUNK_RE.match(item) or QUOTE_RE.match(item)
    return m.group("doc") if m else None


def split_docs(verifier_rows: list[dict]) -> dict[str, set[str]]:
    """split name -> documents cited by the claims of that split."""
    out: dict[str, set[str]] = defaultdict(set)
    for r in verifier_rows:
        for e in r.get("evidence_chunk_ids") or []:
            d = _doc_of_item(e)
            if d:
                out[r["split"]].add(d)
    return dict(out)


def allowed_docs(docs: dict[str, dict], verifier_rows: list[dict], split: str) -> tuple[list[str], dict[str, str]]:
    """(allowed doc ids, {excluded doc id: reason}). A source doc is dropped if it is a copy/excerpt of a doc cited by
    another split, or such a doc is a copy/excerpt of it."""
    by_split = split_docs(verifier_rows)
    mine = by_split.get(split, set())
    others = set().union(*[v for k, v in by_split.items() if k != split]) if len(by_split) > 1 else set()

    def links(d: str) -> set[str]:
        doc = docs.get(d) or {}
        return {x for x in (doc.get("duplicate_of"), (doc.get("meta") or {}).get("near_duplicate_of")) if x}

    excluded = {}
    for d in sorted(mine):
        if d not in docs:
            excluded[d] = "not in the store"
        elif links(d) & others:
            excluded[d] = "copy/excerpt of another split's document"
        elif any(d in links(o) for o in others):
            excluded[d] = "another split's document is a copy/excerpt of it"
    return sorted(d for d in mine if d not in excluded), excluded


# ---- leakage (test data read in-process only) ------------------------------------------------
def _test_material(cfg: dict) -> tuple[list[str], list[str], int]:
    """(test evidence items, test texts for the overlap check, number of malformed items). Never printed."""
    pc = cfg["contradictions"]["pairs"]
    items, texts, bad = [], [], 0
    for r in read_jsonl(pc["test_queries"]):
        texts += [t for t in (r.get("question"), r.get("answer")) if t]
        items += list(r.get("evidence") or [])
    for r in read_jsonl(pc["verifier_claims"]):
        if r.get("split") != pc["source_split"]:
            texts += [r["claim"]] if r.get("claim") else []
            items += list(r.get("evidence_chunk_ids") or [])
    return items, texts, bad


def test_chunks(cfg: dict, corpus, items: list[str]) -> tuple[set[str], int]:
    """Chunk ids that hold a test evidence item (in its doc, across a chunk boundary or as an excerpt elsewhere)."""
    gm = GoldMapper.from_corpus(corpus)
    out, bad = set(), 0
    for it in items:
        try:
            out.update(gm.map_item(it)["gold"])
        except ValueError:          # malformed item: counted, never echoed (the message would quote test text)
            bad += 1
    return out, bad


def leak_hits(pairs: list[dict], texts: list[str], cfg: dict) -> list[str]:
    """Pair ids whose sentence (either side) overlaps a test text under the nlu.overlap criteria."""
    oc = cfg["nlu"]["overlap"]
    stop = {w.lower() for w in cfg["retrieval"]["bm25"]["stopword_list"]}
    hit = []
    for p in pairs:
        for side in ("a", "b"):
            s = p[side]["sentence"]
            if any(sc["exact"] or sc["jaccard"] >= oc["jaccard"] or sc["trigram"] >= oc["trigram_containment"]
                   for sc in (pair_scores(s, t, stop) for t in texts)):
                hit.append(p["id"])
                break
    return hit


# ---- mining ------------------------------------------------------------------------------------
def _kind(e: dict) -> str | None:
    return "percent" if e["label"] == "PERCENT" else e.get("kind")


def _window(text: str, s: int, e: int, qs: int, qe: int, max_chars: int) -> tuple[int, int]:
    """Sentence span, or a window of it around the quantity when the sentence is longer than max_chars (table runs)."""
    if e - s <= max_chars:
        return s, e
    half = max_chars // 2
    a = max(s, min(qs - half, e - max_chars))
    b = min(e, a + max_chars)
    while a > s and not text[a - 1].isspace():     # whole words
        a += 1
    while b < e and not text[b].isspace():
        b -= 1
    return a, b


_NUMTOK = re.compile(r"\d[\d.,]*")


def claims(corpus, rows, cfg: dict) -> list[dict]:
    """One record per (sentence, named entity in it): the value nearest to that entity's mention is its focus."""
    mc = cfg["contradictions"]["pairs"]["mine"]
    stop = {w.lower() for w in cfg["retrieval"]["bm25"]["stopword_list"]}
    out = []
    for i in rows:
        raw = corpus.raw[i]
        text, ents = raw["text"], raw.get("entities") or []
        for s, e in sentences(text):
            inside = [x for x in ents if "start" in x and s <= x["start"] < e]
            qs = [x for x in inside if x["label"] in NUMERIC and _kind(x)]
            if not qs or len(qs) > int(mc["max_quantities"]):
                continue
            toks = re.findall(r"\S+", text[s:e])
            if toks and sum(bool(_NUMTOK.fullmatch(t.strip("(),;%"))) for t in toks) / len(toks) > float(mc["max_number_ratio"]):
                continue                                   # chart / table residue
            words = {w for w in tokenize(text[s:e], stop) if not re.fullmatch(r"[\d.,]+", w)}
            mentions: dict[str, list[tuple[int, int]]] = defaultdict(list)
            for x in inside:
                if x["label"] in NAMED:
                    mentions[x.get("norm") or x["text"]].append((x["start"], x["end"]))

            def gap(q, spans):   # characters between the value and the nearest mention; a value right after wins ties
                return min((q["start"] - e, 0) if q["start"] >= e else (s - q["end"], 1) for s, e in spans)
            for ent, spans in mentions.items():
                q = min(qs, key=lambda q: gap(q, spans))
                a, b = _window(text, s, e, q["start"], q["end"], int(mc["max_sentence_chars"]))
                marked = text[a:q["start"]] + "«" + q["text"] + "»" + text[q["end"]:b]   # display only (pool)
                out.append({"chunk_id": raw["chunk_id"], "doc_id": raw["doc_id"], "span": [a, b], "anchor": ent,
                            "sentence": re.sub(r"\s+", " ", text[a:b]).strip(), "focus": q["text"],
                            "marked": re.sub(r"\s+", " ", marked).strip(),
                            "focus_span": [q["start"], q["end"]], "kind": _kind(q), "named": sorted(mentions),
                            "words": words})
    return out


def mine(corpus, cfg: dict, allowed: list[str], banned_chunks: set[str]) -> list[dict]:
    """Candidate pool (see module doc), best pairs per shared entity first. No labels, no kind predictions."""
    mc = cfg["contradictions"]["pairs"]["mine"]
    rows = [i for i, c in enumerate(corpus.chunk_ids)
            if corpus.doc_ids[i] in set(allowed) and c not in banned_chunks]
    cl = claims(corpus, rows, cfg)
    by_ent: dict[str, list[int]] = defaultdict(list)
    for j, c in enumerate(cl):
        by_ent[c["anchor"]].append(j)
    best: dict[tuple, dict] = {}
    for ent, js in by_ent.items():
        for x in range(len(js)):
            for y in range(x + 1, len(js)):
                a, b = cl[js[x]], cl[js[y]]
                if a["doc_id"] == b["doc_id"] or a["kind"] != b["kind"] or a["focus"] == b["focus"]:
                    continue
                if a["sentence"].lower() == b["sentence"].lower():
                    continue
                inter, union = a["words"] & b["words"], a["words"] | b["words"]
                jac = len(inter) / len(union) if union else 0.0
                if len(inter) < int(mc["min_shared_words"]):
                    continue
                if a["doc_id"] > b["doc_id"]:
                    a, b = b, a
                shared = sorted(set(a["named"]) & set(b["named"]))
                key = (a["chunk_id"], a["focus_span"][0], b["chunk_id"], b["focus_span"][0])   # one pair per value pair
                score = len(shared) + jac
                if key not in best or score > best[key]["score"]:
                    best[key] = {"score": round(score, 4), "jaccard": round(jac, 4), "shared": shared, "entity": ent,
                                 "a": a, "b": b}
    # second route: same measure wording, any entities (finds pairs about different or nested subjects)
    sents: dict[tuple, list[int]] = defaultdict(list)
    for j, c in enumerate(cl):
        sents[(c["chunk_id"], c["span"][0])].append(j)
    keys = sorted(sents)
    thr = float(mc["same_measure_jaccard"])
    for x in range(len(keys)):
        a0 = cl[sents[keys[x]][0]]
        for y in range(x + 1, len(keys)):
            b0 = cl[sents[keys[y]][0]]
            if a0["doc_id"] == b0["doc_id"] or a0["sentence"].lower() == b0["sentence"].lower():
                continue
            union = a0["words"] | b0["words"]
            jac = len(a0["words"] & b0["words"]) / len(union) if union else 0.0
            if jac < thr:
                continue
            for i in sents[keys[x]]:          # first anchored values (sentence order) of the same quantity kind
                k = next((k for k in sents[keys[y]] if cl[k]["kind"] == cl[i]["kind"] and cl[k]["focus"] != cl[i]["focus"]), None)
                if k is None:
                    continue
                a, b = (cl[i], cl[k]) if cl[i]["doc_id"] < cl[k]["doc_id"] else (cl[k], cl[i])
                key = (a["chunk_id"], a["focus_span"][0], b["chunk_id"], b["focus_span"][0])
                if key not in best:
                    best[key] = {"score": round(jac, 4), "jaccard": round(jac, 4),
                                 "shared": sorted(set(a["named"]) & set(b["named"])), "entity": "(same measure)",
                                 "a": a, "b": b}
                break
    groups: dict[str, list[dict]] = defaultdict(list)
    for p in best.values():
        groups[p["entity"]].append(p)
    pool = []
    for ent in sorted(groups, key=lambda e: (-len({p["a"]["doc_id"] for p in groups[e]} | {p["b"]["doc_id"] for p in groups[e]}), e)):
        cap = int(mc["per_measure"] if ent == "(same measure)" else mc["per_entity"])
        for p in sorted(groups[ent], key=lambda p: (-p["score"], p["a"]["chunk_id"], p["b"]["chunk_id"]))[:cap]:
            pool.append(p)
    for k, p in enumerate(pool, 1):
        p["id"] = f"pool{k:03d}"
        for side in ("a", "b"):
            p[side] = {k2: v for k2, v in p[side].items() if k2 != "words"}
    return pool


# ---- pairs file --------------------------------------------------------------------------------
def pick_side(corpus, spec: str, cfg: dict) -> dict:
    """'CHUNK|VALUE' or 'CHUNK|VALUE|N': the N-th (default first) T04 QUANTITY/PERCENT whose text is VALUE, in its sentence
    (cut and windowed like the mined claims)."""
    cid, value, *nth = spec.split("|")
    if cid not in corpus.id2row:
        raise SystemExit(f"{spec}: unknown chunk")
    raw = corpus.raw[corpus.id2row[cid]]
    text = raw["text"]
    qs = [x for x in raw.get("entities") or [] if x["label"] in NUMERIC and "start" in x and x["text"] == value]
    n = int(nth[0]) if nth else 1
    if len(qs) < n:
        raise SystemExit(f"{spec}: no T04 quantity written '{value}' (occurrence {n}) in {cid}")
    q = qs[n - 1]
    s, e = next((s, e) for s, e in sentences(text) if s <= q["start"] < e)
    a, b = _window(text, s, e, q["start"], q["end"], int(cfg["contradictions"]["pairs"]["mine"]["max_sentence_chars"]))
    return {"chunk_id": cid, "sentence": re.sub(r"\s+", " ", text[a:b]).strip(), "focus": q["text"], "span": [a, b],
            "focus_span": [q["start"], q["end"]]}


def to_pair(p: dict, pid: str, via: str = "mined") -> dict:
    side = lambda c: {"chunk_id": c["chunk_id"], "sentence": c["sentence"], "focus": c["focus"], "span": c["span"],
                      "focus_span": c["focus_span"]}
    return {"id": pid, "via": via, "a": side(p["a"]), "b": side(p["b"]), "kind": None}


def marked(corpus, side: dict) -> str:
    """The side's sentence with its compared value in «guillemets» (display only)."""
    text = corpus.raw[corpus.id2row[side["chunk_id"]]]["text"]
    (a, b), (fa, fb) = side["span"], side["focus_span"]
    return re.sub(r"\s+", " ", text[a:fa] + "«" + text[fa:fb] + "»" + text[fb:b]).strip()


def show(pairs: list[dict], corpus, labels: bool = False) -> str:
    """Markdown listing of the pairs: id, both doc#chunk with the document's date, both sentences. Labels only on request."""
    out = []
    for p in pairs:
        head = f"**{p['id']}**" + (f" — {p.get('kind')}" if labels else "")
        out.append(head)
        for s in ("a", "b"):
            c = p[s]
            d = corpus.docs.get(c["chunk_id"].split("#")[0], {})
            out.append(f"- {s.upper()} `{c['chunk_id']}` ({d.get('date') or 'no date'}): {marked(corpus, c)}")
        out.append("")
    return "\n".join(out)


def validate(pairs: list[dict], corpus, allowed: list[str]) -> list[str]:
    """Format, verbatim and source-document errors (dev text only)."""
    errs, seen = [], set()
    for p in pairs:
        pid = p.get("id")
        if not pid or pid in seen:
            errs.append(f"{pid}: missing or duplicate id")
        seen.add(pid)
        if p.get("kind") not in (None,) + LABEL_VALUES:
            errs.append(f"{pid}: kind {p.get('kind')!r} not in {LABEL_VALUES}")
        for side in ("a", "b"):
            c = p.get(side) or {}
            cid = c.get("chunk_id")
            if cid not in corpus.id2row:
                errs.append(f"{pid}.{side}: unknown chunk {cid}")
                continue
            if cid.split("#")[0] not in allowed:
                errs.append(f"{pid}.{side}: {cid} is not from an allowed source document")
            text = corpus.raw[corpus.id2row[cid]]["text"]
            a, b = c.get("span", [0, 0])
            if re.sub(r"\s+", " ", text[a:b]).strip() != c.get("sentence"):
                errs.append(f"{pid}.{side}: sentence is not the verbatim text of {cid}[{a}:{b}]")
            fa, fb = c.get("focus_span", [0, 0])
            if text[fa:fb] != c.get("focus") or not (a <= fa and fb <= b):
                errs.append(f"{pid}.{side}: focus value is not inside the sentence")
        if (p.get("a") or {}).get("chunk_id", "").split("#")[0] == (p.get("b") or {}).get("chunk_id", "").split("#")[0]:
            errs.append(f"{pid}: both sides come from the same document")
    return errs


# ---- label agreement ---------------------------------------------------------------------------
def read_labels(path: str) -> dict[str, tuple[str, str]]:
    """id -> (kind, free text) from a CSV with columns id,kind and one of note/reason; empty kinds are skipped."""
    import csv
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            kind = (r.get("kind") or "").strip().lower()
            if kind:
                if kind not in LABEL_VALUES:
                    raise SystemExit(f"{path}: {r['id']}: kind {kind!r} not in {LABEL_VALUES}")
                out[r["id"].strip()] = (kind, (r.get("note") or r.get("reason") or "").strip())
    return out


def agreement(author: dict, ai: dict, exclude: set[str]) -> dict:
    """Agreement on the pairs both labelled, minus `exclude` (pairs the author saw before labelling or that were demo picks)."""
    ids = sorted(i for i in author if i in ai and i not in exclude)
    same = [i for i in ids if author[i][0] == ai[i][0]]
    return {"compared": ids, "agree": same, "disagree": [i for i in ids if i not in same]}


def finalize(pairs: list[dict], author: dict, ai: dict, blind: set[str], author_set: dict[str, str],
             revise: dict[str, tuple[str, str]], hold: set[str], notes: dict[str, str] | None = None) -> list[dict]:
    """Final label per pair with its provenance. Kind = the author's label when there is one, else the AI draft (which the author
    verified); `revise` then replaces a kind and says why. `hold` pairs stay unlabelled. Both original labels are kept."""
    out = []
    for p in pairs:
        i = p["id"]
        q = {k: v for k, v in p.items() if k not in ("kind", "labelled_by", "author", "ai", "revision", "label_note")}
        a_kind = author[i][0] if i in author else author_set.get(i)
        if i in hold:
            q["kind"] = None
        else:
            q["kind"] = a_kind or ai[i][0]
            q["labelled_by"] = ("author_blind" if i in blind else "author" if a_kind else "ai_drafted_author_verified")
            if a_kind:
                q["author"] = {"kind": a_kind, "note": author[i][1] if i in author else "set after discussion"}
            q["ai"] = {"kind": ai[i][0], "reason": ai[i][1]}
            if notes and i in notes:
                q["label_note"] = notes[i]
            if i in revise:
                q["revision"] = {"from": q["kind"], "to": revise[i][0], "note": revise[i][1]}
                q["kind"] = revise[i][0]
        out.append(q)
    return out


# ---- CLI ---------------------------------------------------------------------------------------
def _setup(cfg: dict):
    from ..ingest.store import Store
    from ..retrieval.base import Corpus
    store = Store(Path(cfg["paths"]["index"]) / "store.jsonl")
    corpus = Corpus.from_store(store, cfg)
    pc = cfg["contradictions"]["pairs"]
    allowed, excluded = allowed_docs(corpus.docs, read_jsonl(pc["verifier_claims"]), pc["source_split"])
    items, texts, _ = _test_material(cfg)
    banned, bad = test_chunks(cfg, corpus, items)
    info = {"allowed_docs": allowed, "excluded_docs": excluded, "test_evidence_items": len(items),
            "test_texts": len(texts), "malformed_test_items": bad,
            "chunks_holding_test_evidence": len(banned),
            "of_them_in_allowed_docs": sum(c.split("#")[0] in allowed for c in banned)}
    return corpus, allowed, banned, texts, info


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("mine", "select", "check", "show", "agree", "finalize"))
    ap.add_argument("path", nargs="?", help="select: pool file; check/show: pairs file (default contradictions.pairs.file)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out")
    ap.add_argument("--ids", help="select: comma-separated pool ids")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"),
                    help="select: a hand-picked pair, each side 'CHUNK|VALUE' or 'CHUNK|VALUE|N' (repeatable)")
    ap.add_argument("--seed", type=int, help="select: shuffle the pairs with this seed before numbering them")
    ap.add_argument("--labels", action="store_true", help="show: print the labels too")
    ap.add_argument("ai_path", nargs="?", help="agree: the AI labels CSV (path = the author's CSV)")
    ap.add_argument("--blind", default="", help="finalize: ids the author labelled before seeing the AI labels")
    ap.add_argument("--author-set", action="append", default=[], metavar="ID=KIND", help="finalize: author label given in chat")
    ap.add_argument("--revise", action="append", default=[], metavar="ID=KIND=NOTE", help="finalize: replace a kind, with a note")
    ap.add_argument("--label-note", action="append", default=[], metavar="ID=TEXT", help="finalize: a note kept with the label")
    ap.add_argument("--hold", default="", help="finalize: ids left unlabelled")
    ap.add_argument("--exclude", default="", help="agree: comma-separated pair ids left out of the count")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    pc = cfg["contradictions"]["pairs"]
    if a.cmd == "agree":
        au, ai = read_labels(a.path), read_labels(a.ai_path)
        ex = {x.strip() for x in a.exclude.split(",") if x.strip()}
        r = agreement(au, ai, ex)
        print(f"author labelled {len(au)} pairs; compared {len(r['compared'])} (excluded: {sorted(ex) or 'none'}): {r['compared']}")
        print(f"agreement {len(r['agree'])}/{len(r['compared'])}")
        for i in r["disagree"]:
            print(f"DISAGREE {i}: author={au[i][0]} ({au[i][1] or 'no note'}) | ai={ai[i][0]} ({ai[i][1]})")
        return
    if a.cmd == "finalize":
        ids = lambda x: {t.strip() for t in x.split(",") if t.strip()}
        pairs = finalize(read_jsonl(pc["file"]), read_labels(a.path), read_labels(a.ai_path), ids(a.blind),
                         dict(x.split("=", 1) for x in a.author_set),
                         {x.split("=", 2)[0]: tuple(x.split("=", 2)[1:]) for x in a.revise}, ids(a.hold),
                         dict(x.split("=", 1) for x in a.label_note))
        Path(pc["file"]).write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
        from collections import Counter
        print(f"wrote {len(pairs)} pairs to {pc['file']}; kinds: {dict(Counter(p['kind'] for p in pairs))}")
        return
    corpus, allowed, banned, texts, info = _setup(cfg)
    print(json.dumps(info, indent=1))
    if a.cmd == "mine":
        pool = mine(corpus, cfg, allowed, banned)
        leaked = set(leak_hits(pool, texts, cfg))
        pool = [p for p in pool if p["id"] not in leaked]
        out = Path(a.out or "pool.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pool), encoding="utf-8")
        print(json.dumps({"pool_pairs": len(pool) + len(leaked), "rejected_by_test_overlap": len(leaked),
                          "written": len(pool), "out": str(out)}, indent=1))
        return
    if a.cmd == "select":
        pool = {p["id"]: p for p in read_jsonl(a.path)} if a.path else {}
        ids = [x.strip() for x in (a.ids or "").split(",") if x.strip()]
        chosen = [(pool[x], "mined") for x in ids]
        chosen += [({"a": pick_side(corpus, sa, cfg), "b": pick_side(corpus, sb, cfg)}, "picked") for sa, sb in a.pair]
        if a.seed is not None:
            random.Random(a.seed).shuffle(chosen)
        pairs = [to_pair(p, f"cp{k:02d}", via) for k, (p, via) in enumerate(chosen, 1)]
        out = Path(a.out or pc["file"])
        out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
        print(f"wrote {len(pairs)} unlabelled pairs to {out}")
        a.path = str(out)
    pairs = read_jsonl(a.path or pc["file"])
    if a.cmd == "show":
        print(show(pairs, corpus, a.labels))
        return
    errs = validate(pairs, corpus, allowed)
    used = {p[s]["chunk_id"] for p in pairs for s in ("a", "b") if isinstance(p.get(s), dict)}
    leaked = leak_hits(pairs, texts, cfg)
    res = {"pairs": len(pairs), "format_errors": len(errs), "pairs_using_test_evidence_chunks":
           sorted(p["id"] for p in pairs if {p["a"]["chunk_id"], p["b"]["chunk_id"]} & banned),
           "pairs_overlapping_test_text": leaked, "chunks_used": len(used),
           "labelled": sum(p.get("kind") is not None for p in pairs)}
    print(json.dumps(res, indent=1))
    for e in errs:
        print("ERROR", e)
    sys.exit(1 if errs or res["pairs_using_test_evidence_chunks"] or leaked else 0)


if __name__ == "__main__":
    main()
