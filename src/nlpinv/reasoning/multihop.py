"""Multi-hop retrieval (T08, exam §4D): decompose a complex question, retrieve per sub-question, merge with provenance.

Pipeline (config `multihop`)
  hop 0     the whole question through the router (= single-shot routed retrieval). Always run.
  detect    T07 intent model raw label `multihop` (nlu.intent.predict) and/or rule cues: comparison phrases ("vs", "compare",
            "rise or fall", "which is bigger", "by how much"), a year range ("from 2022 to 2023"), two questions joined by
            ", and <wh/aux word>", bridge phrasing ("the company that built X"). Not detected -> hop 0 is the answer.
  decompose `llm`: small local instruct model (models.llm, greedy) with the fixed prompt PROMPT; a sub-question may name the
            answer of an earlier one as #1/#2 (bridge). Output that does not parse falls back to the rules; a single item
            means "one question" (hop 0 only). `rules`: clause split on ", and <wh/aux>", then a year range -> one
            sub-question per year, a comparison of >= 2 linked entities -> one per entity, "the <noun> that ..." -> bridge pair.
            Sub-questions with < min_subquery_words content words are dropped; at most max_hops are kept.
  bridge    #k in a sub-question is replaced by the entity resolved from hop k's top chunks: stored T04 entities of the
            expected label (from the bridge noun, e.g. company -> ORG), not already in hop k's query, scored by rank-weighted
            mentions x graph idf + a bonus when a stored relation links it to a hop-k query entity.
  retrieve  every sub-question goes through Router.search(q, trace=trace) (one trace["retrieval"] entry each).
  merge     interleave (round-robin by rank, hop 0 first, dedup, k slots: the same budget as single-shot) | rrf (weighted
            RRF across hops, ablation). Provenance: for every merged chunk, the (hop, rank) pairs that retrieved it.
  fallback  if the merged list holds no doc that hop 0's top-k lacks, the sub-questions added nothing: return hop 0.
            Uses retrieved results only, never gold.
After retrieval (read-only, never changes ranking, merging or fallback)
  evidence table   per sub-question: the merged chunks that answer it with their stored T04 numbers (norm_value/norm_unit)
                   and entities. No arithmetic and no answer wording here (T10 uses the normalised values).
  single-passage   heuristic, no LLM: a chunk covers a sub-question if one sentence (coverage.scope) holds its key entity
                   (highest-idf graph-linked entity), its year (if it names one) and a number. If no single retrieved chunk
                   covers all sub-questions, the answer needs combined evidence.

CLI demo:  python -m nlpinv.reasoning.multihop "How much offshore wind capacity did the UK award in CfD Allocation Round 4,
           and what is the UK's offshore wind target for 2030?" [--decomposer rules|llm] [--merge interleave|rrf]
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from ..enrich import ner
from ..retrieval.base import _YEAR
from ..retrieval.bm25 import tokenize
from ..retrieval.fusion import rrf
from ..schema import Hit

log = logging.getLogger("nlpinv.reasoning.multihop")

PROMPT = """You split questions for a document search system about renewable energy.
Return ONLY a JSON list of sub-questions, each answerable by one passage.
Rules:
- If the question asks for one fact, return a list with the question unchanged.
- Comparisons or changes over time: one sub-question per item or per year.
- Two questions joined by "and": one sub-question each, repeating the subject.
- If a sub-question needs the answer of an earlier one, write #1 (answer of sub-question 1) or #2 in its place.
- At most {max_hops} sub-questions. No explanations.
Examples:
Q: Which country installed more solar capacity in 2021, Freedonia or Sylvania?
["How much solar capacity did Freedonia install in 2021?", "How much solar capacity did Sylvania install in 2021?"]
Q: What is the capacity of the wind farm built by the company that won the Northwind Bay tender?
["Which company won the Northwind Bay tender?", "What is the capacity of the wind farm built by #1?"]
Q: How did hydropower output in Ruritania change between 2015 and 2020?
["What was hydropower output in Ruritania in 2015?", "What was hydropower output in Ruritania in 2020?"]
Q: What is the levelised cost of offshore wind in Freedonia?
["What is the levelised cost of offshore wind in Freedonia?"]"""

_PLACEHOLDER = re.compile(r"#([1-9])")
_NUM = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*(?![\w])")
_WORDPOS = re.compile(r"[A-Za-z0-9]+")
_AUX_LEAD = re.compile(r"^\s*(?:did|does|do|has|have|is|was|were|are)\s+", re.I)
NUMERIC = ("QUANTITY", "PERCENT")
NAMED = ("ORG", "GPE", "PROJECT", "PER")
_YEAR_RANGE = re.compile(r"(?<!\d)(?:19|20)\d\d\s*[-–]\s*(?:(?:19|20)\d\d|\d\d)(?!\d)")


# ---- data --------------------------------------------------------------------------------
@dataclass
class SubQuestion:
    text: str                       # as decomposed (may hold #k)
    kind: str                       # llm | clause | year | comparison | bridge-1 | bridge-2
    query: str = ""                 # what was searched (#k filled in)
    bridge: dict | None = None      # {"placeholder", "from_hop", "label", "entity", "candidates"}


@dataclass
class Hop:
    hop: int
    query: str
    hits: list[Hit]
    ms: float
    sub: SubQuestion | None = None


@dataclass
class MultiHopResult:
    question: str
    detected: bool
    reasons: list[str]
    decomposer: str                 # none | rules | llm:<model> | llm:<model>->rules
    sub_questions: list[SubQuestion]
    hops: list[Hop]
    merged: list[Hit]
    provenance: dict[str, list[dict]]
    merge: str
    fallback: str | None            # not_detected | no_decomposition | no_new_docs | None (multi-hop result used)
    llm_output: str | None = None
    timings: dict = field(default_factory=dict)
    table: list[dict] | None = None
    single_passage: dict | None = None

    @property
    def evidence(self) -> list[str]:
        return [h.chunk_id for h in self.merged]


# ---- detection ---------------------------------------------------------------------------
def _phrase_re(phrases) -> re.Pattern:
    alts = sorted((re.escape(p).replace(r"\ ", r"\s+") for p in phrases), key=len, reverse=True)
    return re.compile(r"(?<![\w])(?:" + "|".join(alts) + r")(?![\w])", re.I)


class Rules:
    """Compiled rule cues from config `multihop.detect`."""

    def __init__(self, cfg: dict):
        d = cfg["multihop"]["detect"]
        self.comparison = _phrase_re(d["comparison_phrases"])
        lead = "|".join(re.escape(w) for w in d["clause_lead_words"])
        self.clause = re.compile(r"\s*[,;]?\s+and\s+(?=(?:" + lead + r")\b)", re.I)
        self.bridge_nouns = {k.lower(): v for k, v in d["bridge_nouns"].items()}
        nouns = "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in sorted(self.bridge_nouns, key=len, reverse=True))
        self.bridge = re.compile(r"\bthe\s+(" + nouns + r")\s+(?:that|which|who)\s+", re.I)
        self.year_range = re.compile(r"\b(?:from|between)\s+((?:19|20)\d\d)\s+(?:to|and|-)\s+((?:19|20)\d\d)\b", re.I)
        self.stop = frozenset(w.lower() for w in cfg["retrieval"]["bm25"]["stopword_list"])
        self.min_words = int(cfg["multihop"]["min_subquery_words"])

    def cues(self, q: str) -> list[str]:
        out = [f"comparison:{m.group(0).lower()}" for m in self.comparison.finditer(q)]
        out += [f"year_range:{a}-{b}" for a, b in self.year_range.findall(q)]
        out += [f"and_clause:{re.sub(r'[^a-z]', '', q[m.end():].split()[0].lower())}" for m in self.clause.finditer(q)]
        out += [f"bridge:the {m.group(1).lower()} that" for m in self.bridge.finditer(q)]
        return out

    def content_words(self, q: str) -> int:
        return len([w for w in tokenize(_PLACEHOLDER.sub(" ", q), self.stop) if not w.isdigit() or _YEAR.fullmatch(w)])


def detect(q: str, rules: Rules, intent_fn: Callable | None = None) -> tuple[bool, list[str]]:
    reasons = []
    if intent_fn is not None:
        out = intent_fn(q)
        label = out[0] if isinstance(out, (tuple, list)) else out
        if label == "multihop":
            reasons.append("intent_model:multihop")
    reasons += rules.cues(q)
    return bool(reasons), reasons


# ---- rule decomposition ----------------------------------------------------------------------
def _spans(q: str, linker) -> tuple[str, list[tuple[str, int, int]]]:
    """ASCII-folded question and its graph-linked entity spans as character offsets in it."""
    text = ner.ascii_fold(q)
    if linker is None:
        return text, []
    words = list(_WORDPOS.finditer(text))
    out = []
    for node, s, e in linker(q):
        if s < len(words) and e - 1 < len(words):
            out.append((node, words[s].start(), words[e - 1].end()))
    return text, out


def _tidy(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" ,;")
    s = re.sub(r"\s+([,?.])", r"\1", s)
    return (s.rstrip("?.") + "?") if s else s


def _split_clauses(q: str, rules: Rules, linker) -> list[str]:
    parts = [p for p in rules.clause.split(q.strip()) if p and p.strip()]
    if len(parts) < 2:
        return [q.strip()]
    first_ents = [n for n, _, _ in _spans(parts[0], linker)[1]]
    out = [_tidy(parts[0])]
    for p in parts[1:]:
        ents = {n for n, _, _ in _spans(p, linker)[1]}
        carry = [n for n in dict.fromkeys(first_ents) if n not in ents]
        out.append(_tidy(p.rstrip(" ?") + (" (" + ", ".join(carry) + ")" if carry else "")))
    return out


def _expand(clause: str, rules: Rules, linker) -> list[SubQuestion]:
    m = rules.year_range.search(clause)
    if m:
        base = rules.comparison.sub(" ", clause[:m.start()] + " " + clause[m.end():])
        base = _AUX_LEAD.sub("", base).strip(" ,?")
        return [SubQuestion(_tidy(f"{base} in {y}"), "year") for y in (m.group(1), m.group(2))]
    if rules.comparison.search(clause):
        text, spans = _spans(clause, linker)
        uniq = list(dict.fromkeys(n for n, _, _ in spans))
        if len(uniq) >= 2:
            out = []
            for node in uniq:
                t = text
                for n, s, e in sorted(spans, key=lambda x: -x[1]):
                    if n != node:   # drop the other entity with the connector that joined it ("A or B", "A and B")
                        left = re.search(r",?\s*\b(?:or|and|vs\.?|versus)\s*$", t[:s])
                        right = re.match(r"\s*,?\s*(?:or|and|vs\.?|versus)\b", t[e:])
                        s = left.start() if left else s
                        e = e + right.end() if (right and not left) else e
                        t = t[:s] + " " + t[e:]
                t = rules.comparison.sub(" ", t).strip()
                out.append(SubQuestion(_tidy(t), "comparison"))
            return out
    return [SubQuestion(_tidy(clause), "clause")]


def _bridge(q: str, rules: Rules, linker) -> list[SubQuestion] | None:
    m = rules.bridge.search(q)
    if not m:
        return None
    noun = re.sub(r"\s+", " ", m.group(1).lower())
    text, spans = _spans(q, linker)
    # the relative clause ends after the first linked entity inside it, else at a comma / question mark
    after = [(s, e) for _, s, e in spans if s >= m.end()]
    stop = re.search(r"[,?.;]", text[m.end():])
    end = after[0][1] if after else (m.end() + stop.start() if stop else len(text))
    rel = text[m.end():end].strip()
    if not rel:
        return None
    h1 = SubQuestion(_tidy(f"Which {noun} {rel}"), "bridge-1")
    h2 = SubQuestion(_tidy(text[:m.start()] + "#1" + text[end:]), "bridge-2")
    return [h1, h2]


def rule_decompose(q: str, rules: Rules, linker=None, max_hops: int = 3) -> list[SubQuestion]:
    subs = _bridge(q, rules, linker)
    if subs is None:
        subs = [s for c in _split_clauses(q, rules, linker) for s in _expand(c, rules, linker)]
    return _clean(subs, rules, max_hops)


def _clean(subs: list[SubQuestion], rules: Rules, max_hops: int) -> list[SubQuestion]:
    out, seen = [], set()
    for s in subs:
        key = s.text.lower()
        own = re.sub(r"\s*\([^)]*\)\?$", "?", s.text)       # entities carried over from the first clause do not count
        need = rules.min_words if s.kind in ("clause", "llm") else 1   # year / comparison / bridge parts are structural
        if key in seen or rules.content_words(own) < need:
            continue
        seen.add(key)
        out.append(s)
    out = out[:max_hops]
    # a placeholder must point to an earlier kept sub-question
    return [s for i, s in enumerate(out) if all(1 <= int(k) <= i for k in _PLACEHOLDER.findall(s.text))]


# ---- LLM decomposition -----------------------------------------------------------------------------
def parse_llm(text: str) -> list[str] | None:
    """JSON list of strings from the model output (first [...] block), else numbered / dashed lines. None = no parse."""
    m = re.search(r"\[.*?\]", text, re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                return [x.strip() for x in v if x.strip()]
        except json.JSONDecodeError:
            pass
    lines = [re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", l).strip() for l in text.splitlines()
             if re.match(r"^\s*(?:\d+[.)]|[-*])\s+\S", l)]
    return lines or None


def llm_decompose(q: str, llm_fn: Callable[[str, str], str], rules: Rules, max_hops: int) -> tuple[list[SubQuestion] | None, str]:
    """(sub-questions or None when the output does not parse, raw output). One item -> [] (one question: hop 0 only)."""
    raw = llm_fn(PROMPT.format(max_hops=max_hops), f"Q: {q}")
    items = parse_llm(raw)
    if items is None:
        return None, raw
    if len(items) < 2:
        return [], raw
    return _clean([SubQuestion(_tidy(x), "llm") for x in items], rules, max_hops), raw


# ---- bridge resolution -------------------------------------------------------------------------
def _noun_label(text: str, rules: Rules) -> str | None:
    for noun, label in sorted(rules.bridge_nouns.items(), key=lambda x: -len(x[0])):
        if re.search(r"\b" + re.escape(noun).replace(r"\ ", r"\s+") + r"\b", text, re.I):
            return label
    return None


def resolve_bridge(hop: Hop, label: str | None, router, cfg: dict) -> tuple[str | None, list[dict]]:
    """Entity named by hop `hop`'s top chunks that answers it (see module doc). Returns (entity, top candidates)."""
    bc = cfg["multihop"]["bridge"]
    graph, corpus = router.graph, router.corpus
    asked = set(graph.link_entities(hop.query)) if graph is not None else set()
    generic = getattr(graph, "generic", set()) if graph is not None else set()
    idf = getattr(graph, "idf", {}) if graph is not None else {}
    labels = {label} if label else set(cfg["retrieval"]["graph"]["labels"])
    cue = {ner.fold(w): rel for rel, ws in cfg["retrieval"]["graph"]["relation_cues"].items() for w in ws}
    rels = {cue[w] for w in ner.fold(hop.query).split() if w in cue}
    score: dict[str, float] = {}
    related: set[str] = set()
    for r, h in enumerate(hop.hits[:int(bc["top_chunks"])]):
        i = corpus.id2row[h.chunk_id]
        raw, doc = corpus.raw[i], corpus.doc_of(i)
        w = 1.0 / (r + 1)
        for e in ner.entities_of(raw, doc, cfg):
            n = e.get("norm") or e["text"]
            if e["label"] not in labels or n in asked or n in generic:
                continue
            score[n] = score.get(n, 0.0) + w * idf.get(n, 1.0)
        for rel in raw.get("relations") or []:
            if rels and rel["rel"] not in rels:
                continue
            for a, b in ((rel["head"], rel["tail"]), (rel["tail"], rel["head"])):
                if a in asked and b not in asked and b in score:
                    related.add(b)
    # a stored relation with a hop-k query entity (of the asked type, if the query names one) outranks co-occurrence
    cands = sorted(score.items(), key=lambda x: (x[0] not in related, -x[1], x[0]))
    return (cands[0][0] if cands else None), [{"entity": n, "score": round(s, 3), "relation": n in related}
                                              for n, s in cands[:5]]


# ---- merging -------------------------------------------------------------------------------
def interleave(lists: list[list[Hit]], k: int) -> list[Hit]:
    out, seen = [], set()
    for r in range(max((len(l) for l in lists), default=0)):
        for l in lists:
            if r < len(l) and l[r].chunk_id not in seen:
                seen.add(l[r].chunk_id)
                out.append(l[r])
                if len(out) == k:
                    return _rescore(out)
    return _rescore(out)


def _rescore(hits: list[Hit]) -> list[Hit]:
    return [Hit(h.chunk_id, round(1.0 / (i + 1), 6), "multihop") for i, h in enumerate(hits)]


def merge_hops(hops: list[Hop], k: int, method: str, cfg: dict) -> list[Hit]:
    if method == "interleave":
        return interleave([h.hits for h in hops], k)
    if method == "rrf":
        w = cfg["multihop"]["rrf_hop_weights"]
        runs = {f"hop{h.hop}": h.hits for h in hops}
        weights = {f"hop{h.hop}": float(w["original"] if h.hop == 0 else w["sub"]) for h in hops}
        return [Hit(h.chunk_id, h.score, "multihop") for h in rrf(runs, weights, int(cfg["retrieval"]["rrf_k"]))[:k]]
    raise ValueError(f"unknown merge {method!r}; allowed: interleave, rrf")


def provenance(hops: list[Hop], ids: list[str]) -> dict[str, list[dict]]:
    want = set(ids)
    out: dict[str, list[dict]] = {c: [] for c in ids}
    for h in hops:
        for r, hit in enumerate(h.hits, 1):
            if hit.chunk_id in want:
                out[hit.chunk_id].append({"hop": h.hop, "rank": r})
    return out


def apply_fallback(hops: list[Hop], merged: list[Hit]) -> tuple[list[Hit], str | None]:
    """Retrieved results only: keep the merge if it holds a doc absent from hop 0's top-k, else hop 0."""
    docs0 = {h.chunk_id.split("#")[0] for h in hops[0].hits}
    if any(h.chunk_id.split("#")[0] not in docs0 for h in merged):
        return merged, None
    return list(hops[0].hits), "no_new_docs"


# ---- runner --------------------------------------------------------------------------------
class MultiHop:
    def __init__(self, router, cfg: dict, llm_fn: Callable[[str, str], str] | None = None,
                 intent_fn: Callable | None = None, llm_name: str | None = None):
        self.router, self.cfg = router, cfg
        self.mc = cfg["multihop"]
        self.rules = Rules(cfg)
        self.intent_fn = intent_fn
        self.llm_name = llm_name or self.mc["llm"].get("model") or cfg["models"]["llm"]
        self._llm_fn = llm_fn
        g = router.graph
        self.linker = g.link_spans if g is not None else None

    @classmethod
    def load(cls, cfg: dict, router=None, llm_name: str | None = None) -> "MultiHop":
        from ..retrieval.router import Router
        router = router or Router.load(cfg)
        return cls(router, cfg, intent_fn=default_intent_fn(cfg), llm_name=llm_name)

    def llm_fn(self, system: str, user: str) -> str:
        if self._llm_fn is not None:
            return self._llm_fn(system, user)
        from .. import models
        return models.chat(self.llm_name, system, user, int(self.mc["llm"]["max_new_tokens"]))

    def decompose(self, q: str, decomposer: str) -> tuple[list[SubQuestion], str, str | None]:
        mh = int(self.mc["max_hops"])
        if decomposer == "rules":
            return rule_decompose(q, self.rules, self.linker, mh), "rules", None
        if decomposer != "llm":
            raise ValueError(f"unknown decomposer {decomposer!r}; allowed: llm, rules")
        subs, raw = llm_decompose(q, self.llm_fn, self.rules, mh)
        name = f"llm:{self.llm_name}"
        if subs is None:
            return rule_decompose(q, self.rules, self.linker, mh), name + "->rules", raw
        return subs, name, raw

    def run(self, question: str, k: int | None = None, decomposer: str | None = None, merge: str | None = None,
            trace: dict | None = None, evidence_table: bool = True) -> MultiHopResult:
        k = k or int(self.cfg["retrieval"]["top_k"])
        decomposer = decomposer or self.mc["decomposer"]
        merge = merge or self.mc["merge"]
        trace = trace if trace is not None else {}
        t0 = time.perf_counter()
        hops = [self._search(0, question, k, trace)]
        detected, reasons = detect(question, self.rules, self.intent_fn)
        t_det = time.perf_counter()
        subs, used, raw, fallback = [], "none", None, None
        if not detected:
            fallback = "not_detected"
        else:
            subs, used, raw = self.decompose(question, decomposer)
            if len(subs) < 2:
                fallback = "no_decomposition"
        t_dec = time.perf_counter()
        if fallback is None:
            for i, s in enumerate(subs, 1):
                s.query = self._fill(s, hops)
                hops.append(self._search(i, s.query, k, trace, s))
            merged, fallback = merged_or_fallback(hops, k, merge, self.cfg, self.mc["fallback_new_docs"])
        else:
            merged = list(hops[0].hits)
        t_end = time.perf_counter()
        ids = [h.chunk_id for h in merged]
        res = MultiHopResult(question, detected, reasons, used, subs, hops, merged, provenance(hops, ids), merge, fallback,
                             raw, {"detect_ms": round(1000 * (t_det - t0) - hops[0].ms, 1),
                                   "decompose_ms": round(1000 * (t_dec - t_det), 1),
                                   "retrieval_ms": round(sum(h.ms for h in hops), 1),
                                   "total_ms": round(1000 * (t_end - t0), 1)})
        if evidence_table:
            add_evidence_table(res, self.router, self.cfg)
        trace["multihop"] = trace_entry(res)
        return res

    def _fill(self, s: SubQuestion, hops: list[Hop]) -> str:
        m = _PLACEHOLDER.search(s.text)
        if not m:
            return s.text
        src = hops[int(m.group(1))]
        label = _noun_label(src.query, self.rules)
        ent, cands = resolve_bridge(src, label, self.router, self.cfg)
        s.bridge = {"placeholder": m.group(0), "from_hop": src.hop, "label": label, "entity": ent, "candidates": cands}
        filled = _PLACEHOLDER.sub(ent or " ", s.text)
        return re.sub(r"\s+", " ", filled).strip()

    def _search(self, i: int, q: str, k: int, trace: dict, sub: SubQuestion | None = None) -> Hop:
        t = time.perf_counter()
        hits = self.router.search(q, k, trace=trace)
        return Hop(i, q, hits, round(1000 * (time.perf_counter() - t), 1), sub)


def merged_or_fallback(hops: list[Hop], k: int, merge: str, cfg: dict, use_fallback: bool = True):
    merged = merge_hops(hops, k, merge, cfg)
    return apply_fallback(hops, merged) if use_fallback else (merged, None)


def default_intent_fn(cfg: dict) -> Callable | None:
    """Raw T07 label (incl. multihop) when enabled and the saved model exists; None -> rule cues only."""
    from pathlib import Path
    if not cfg["multihop"]["detect"]["use_intent_model"]:
        return None
    if not (Path(cfg["nlu"]["intent"]["model_dir"]) / "config.json").exists():
        log.warning("no intent model in %s: multi-hop detection uses rule cues only", cfg["nlu"]["intent"]["model_dir"])
        return None
    from ..nlu.intent import predict
    return lambda q: predict(q, cfg)


# ---- evidence table + single-passage check (read-only, after merging) ----------------------------
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])|\n\s*\n")


def sentences(text: str) -> list[tuple[int, int]]:
    out, start = [], 0
    for m in _SENT.finditer(text):
        if text[start:m.start()].strip():
            out.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        out.append((start, len(text)))
    return out


def key_entity(q: str, router) -> str | None:
    g = router.graph
    if g is None:
        return None
    ents = g.link_entities(q)
    named = [n for n in ents if g.label_of.get(n) in NAMED] or ents   # "Offshore wind" (an IRENA table category) is not a name
    return max(named, key=lambda n: (g.idf.get(n, 0.0), -ents.index(n))) if named else None


def coverage(chunk_id: str, q: str, key: str | None, router, cfg: dict) -> dict:
    """Heuristic: does one sentence (or the chunk, coverage.scope) hold the key entity, the year of `q` (if any) and a number?"""
    corpus, g = router.corpus, router.graph
    i = corpus.id2row[chunk_id]
    raw, doc = corpus.raw[i], corpus.doc_of(i)
    text = raw["text"]
    years = set(_YEAR.findall(q))
    ents = ner.entities_of(raw, doc, cfg)
    spans = sentences(text) if cfg["multihop"]["coverage"]["scope"] == "sentence" else [(0, len(text))]
    if doc["fmt"] in ("csv", "json"):
        spans = [(0, len(text))]                       # one row = one record
    if key is None:
        return {"covers": False, "why": "no key entity in the sub-question"}
    for s, e in spans:
        sent = text[s:e]
        inside = [x for x in ents if "start" not in x or s <= x.get("start", -1) < e]
        has_ent = any((x.get("norm") or x["text"]) == key for x in inside) or (g is not None and key in g.link_entities(sent))
        plain = _YEAR_RANGE.sub(" ", sent)                 # "2023-2027" is a period, not the year asked about
        has_year = not years or any(y in years for y in _YEAR.findall(plain))
        nums = [x for x in inside if x["label"] in NUMERIC]
        masked = list(sent)                                # digits inside entity names ("Hornsea 2", "AR4") are not values
        for x in inside:
            if x["label"] not in NUMERIC and "start" in x:
                for j in range(max(x["start"] - s, 0), min(x["end"] - s, len(sent))):
                    masked[j] = " "
        masked = _YEAR_RANGE.sub(" ", "".join(masked))
        if g is not None and key is not None:
            masked = re.sub(re.escape(key), " ", masked, flags=re.I)
        has_num = bool(nums) or any(not _YEAR.fullmatch(n) for n in _NUM.findall(masked))
        if has_ent and has_year and has_num:
            return {"covers": True, "span": [s, e], "sentence": re.sub(r"\s+", " ", sent).strip()[:300],
                    "values": [_val(x) for x in nums]}
    return {"covers": False, "why": "no sentence with key entity + year + number"}


def _val(x: dict) -> dict:
    return {k: x[k] for k in ("text", "label", "norm_value", "norm_unit", "kind") if x.get(k) is not None}


def add_evidence_table(res: MultiHopResult, router, cfg: dict) -> None:
    """Fills res.table and res.single_passage from the merged evidence. Reads only: never touches hops/merged/fallback."""
    tc = cfg["multihop"]["table"]
    corpus = router.corpus
    subs = [(h.hop, h.query) for h in res.hops if h.hop > 0] or [(0, res.question)]
    merged = [h.chunk_id for h in res.merged]
    rows, covers_by_chunk = [], {c: set() for c in merged}
    for hop, q in subs:
        key = key_entity(q, router)
        cov = {c: coverage(c, q, key, router, cfg) for c in merged}
        for c, v in cov.items():
            if v["covers"]:
                covers_by_chunk[c].add(hop)
        found = [p["rank"] for c in merged for p in res.provenance.get(c, []) if p["hop"] == hop]
        own = [c for c in merged if any(p["hop"] == hop for p in res.provenance.get(c, []))]
        order = sorted(merged, key=lambda c: (not cov[c]["covers"], c not in own, merged.index(c)))
        chunks = []
        for c in order[:int(tc["chunks_per_hop"])]:
            i = corpus.id2row[c]
            raw, doc = corpus.raw[i], corpus.doc_of(i)
            ents = ner.entities_of(raw, doc, cfg)
            vals = cov[c].get("values") or [_val(x) for x in ents if x["label"] in NUMERIC]
            chunks.append({"chunk_id": c, "doc_id": raw["doc_id"], "covers": cov[c]["covers"],
                           "found_by_this_hop": c in own, "sentence": cov[c].get("sentence"),
                           "values": vals[:int(tc["max_values"])],
                           "entities": sorted({x.get("norm") or x["text"] for x in ents
                                               if x["label"] in ("ORG", "GPE", "PROJECT", "PER")})[:10]})
        rows.append({"hop": hop, "sub_question": q, "key_entity": key, "years": sorted(set(_YEAR.findall(q))),
                     "covered": any(v["covers"] for v in cov.values()), "n_found": len(found), "chunks": chunks})
    need = {hop for hop, _ in subs}
    single = [c for c, s in covers_by_chunk.items() if need and s >= need]
    all_cov = all(r["covered"] for r in rows)
    res.table = rows
    res.single_passage = {
        "heuristic": "a chunk covers a sub-question if one sentence holds its key entity, its year (if any) and a number",
        "n_sub_questions": len(subs),
        "single_chunk_covers_all": bool(single), "covering_single_chunks": single,
        "all_sub_questions_covered": all_cov,
        "needs_combined_evidence": (len(subs) >= 2 and all_cov and not single),
        "covers_by_chunk": {c: sorted(s) for c, s in covers_by_chunk.items() if s},
    }


# ---- trace + CLI -------------------------------------------------------------------------------
def trace_entry(res: MultiHopResult) -> dict:
    return {"detected": res.detected, "reasons": res.reasons, "decomposer": res.decomposer, "llm_output": res.llm_output,
            "sub_questions": [asdict(s) for s in res.sub_questions],
            "hops": [{"hop": h.hop, "query": h.query, "top": [x.chunk_id for x in h.hits], "ms": h.ms} for h in res.hops],
            "merge": res.merge, "fallback": res.fallback, "merged": res.evidence, "provenance": res.provenance,
            "timings": res.timings, "single_passage": res.single_passage}


def print_result(res: MultiHopResult, router) -> None:
    c = router.corpus
    print(f"Q: {res.question}")
    print(f"detected={res.detected} reasons={res.reasons}")
    print(f"decomposer={res.decomposer} fallback={res.fallback} merge={res.merge} timings={res.timings}")
    if res.llm_output is not None:
        print(f"LLM output: {res.llm_output!r}")
    for h in res.hops:
        extra = ""
        if h.sub is not None:
            extra = f" [{h.sub.kind}] decomposed as: {h.sub.text!r}"
            if h.sub.bridge:
                extra += f" bridge {h.sub.bridge['placeholder']} <- {h.sub.bridge['entity']!r} (label {h.sub.bridge['label']}, " \
                         f"candidates {h.sub.bridge['candidates'][:3]})"
        print(f"\nhop {h.hop}: {h.query!r}{extra}  ({h.ms} ms)")
        print("   top: " + ", ".join(x.chunk_id for x in h.hits))
    print("\nmerged evidence (chunk <- (hop, rank) ...):")
    for i, h in enumerate(res.merged, 1):
        text = c.texts[c.id2row[h.chunk_id]].replace("\n", " ")
        prov = " ".join(f"(h{p['hop']},r{p['rank']})" for p in res.provenance[h.chunk_id])
        print(f"{i:2}. {h.chunk_id:10} {prov:24} {text[:110]}")
    if res.table is not None:
        print("\nevidence table (read-only; values are stored T04 entities):")
        for r in res.table:
            print(f"  hop {r['hop']}: {r['sub_question']!r} key={r['key_entity']!r} years={r['years']} covered={r['covered']}")
            for ch in r["chunks"]:
                vals = ", ".join(f"{v['text']}" + (f"={v['norm_value']:g} {v['norm_unit']}" if 'norm_value' in v else "")
                                 for v in ch["values"])
                print(f"     {ch['chunk_id']:10} covers={ch['covers']!s:5} by_this_hop={ch['found_by_this_hop']!s:5} [{vals}]")
                if ch["sentence"]:
                    print(f"        \"{ch['sentence'][:200]}\"")
        sp = res.single_passage
        print(f"\nsingle-passage check (heuristic): single chunk covers all = {sp['single_chunk_covers_all']} "
              f"{sp['covering_single_chunks']}; all sub-questions covered = {sp['all_sub_questions_covered']}; "
              f"needs combined evidence = {sp['needs_combined_evidence']}")


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description="Multi-hop retrieval demo: print the decomposition, hops and merged evidence")
    ap.add_argument("question")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--decomposer", choices=("llm", "rules"))
    ap.add_argument("--llm", help="model name (default models.llm)")
    ap.add_argument("--merge", choices=("interleave", "rrf"))
    ap.add_argument("-k", type=int)
    ap.add_argument("--json", action="store_true", help="also print the full trace as JSON")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    cfg = load_config(a.config)
    mh = MultiHop.load(cfg, llm_name=a.llm)
    trace: dict = {}
    res = mh.run(a.question, a.k, a.decomposer, a.merge, trace=trace)
    print_result(res, mh.router)
    if a.json:
        print(json.dumps(trace, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
