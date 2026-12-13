"""T10 claim verification (exam §4F): is a generated claim supported by its cited evidence? More than an LLM self-check.

Three independent signals, then a small rule with thresholds tuned on the DEV split of eval/verifier_claims.jsonl only:
  numbers    every number of the claim (nlpinv.numbers: units -> base units, written-precision intervals, bound words such as
             "nearly"; dates compared by year/month) must agree with a number of the same kind and base unit in the evidence.
             matched / mismatched (the evidence has that kind of number but none agrees) / absent (it has none)
  grounding  every capitalised name of the claim (and its T04 alias / terminology synonym) must occur in the evidence
  NLI        cross-encoder (nlu.nli) on number-normalised text: "1.3 GW" and "1,320 MW" both become "... MW" first, because the
             raw model calls them a contradiction (T07 hand-off). Entailment = max over the evidence items and their
             concatenation; contradiction = on the concatenation (one irrelevant item must not contradict)
Decision (verification.thresholds):
  contradicted  numbers mismatched and NLI contradiction >= contradict_numeric, or NLI contradiction >= contradict
  supported     NLI entailment >= support, no mismatched or absent number, every name grounded
  unsupported   otherwise
Pipeline policy (verification.policy): an unsupported claim whose numbers all match and whose names are all grounded, with
no contradiction signal, is an INFERENCE (moved to Answer.inferences, flagged), else it is dropped.
The NLI model and the LLM are injected (tests use fakes; no download on CPU).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass, field

from .. import numbers as N
from ..enrich.ner import alias_map, fold, rule_entities
from .normalize import bound_of, canon_text, fmt_number, interval, synonym_map

LABELS = ("supported", "unsupported", "contradicted")
_UP, _AL = "A-ZÀ-ÖØ-Þ", "A-Za-zÀ-ÖØ-öø-ÿ"     # Latin-1 letters too: "Ørsted", "Énergie"
_CAP = re.compile(rf"(?<![{_AL}0-9])(?:[{_UP}][{_AL}0-9&\-]*(?:'s|’s)?|[{_UP}]{{2,}}[a-z]?)(?![{_AL}0-9])")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])|\n{2,}")


@dataclass
class Thresholds:
    support: float = 0.5
    contradict: float = 0.5
    contradict_numeric: float = 0.5

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Thresholds":
        t = cfg.get("verification", {}).get("thresholds", {})
        return cls(**{k: float(t[k]) for k in ("support", "contradict", "contradict_numeric") if k in t})


@dataclass
class Variant:
    """Which signals the decision may use (full verifier and its ablations / baselines)."""
    numeric: bool = True
    grounding: bool = True
    normalise: bool = True
    name: str = "full"


# ---- numbers ----------------------------------------------------------------------------------------
def numbers_of(text: str, cfg: dict) -> list[dict]:
    """Number spans (nlpinv.numbers) outside PROJECT names, plus DATE spans as kind 'date' (norm '2023' or '2023-10')."""
    ents = rule_entities(text, cfg)
    proj = [(e["start"], e["end"]) for e in ents if e["label"] == "PROJECT"]
    dates = [dict(e, kind="date") for e in ents if e["label"] == "DATE"]
    taken = proj + [(d["start"], d["end"]) for d in dates]
    out = [q for q in N.parse(text, cfg) if all(q["end"] <= a or q["start"] >= b for a, b in taken)]
    return sorted(out + dates, key=lambda e: e["start"])


def _iv(q: dict, text: str, nums: dict) -> tuple[float, float]:
    return interval(q, bound_of(text, q["start"], nums["bounds"]), nums)


def _date_ok(a: str, b: str) -> bool:
    return a.startswith(b) or b.startswith(a)          # "2023" agrees with "2023-10"; "2022-10" does not with "2023-10"


def match_numbers(claim: str, evidence: str, cfg: dict, strict: bool = False) -> dict:
    """strict (evidence is a table, no prose): a figure must match one of its own kind and unit; a bare number of the same
    value does not count ("Empire Wind 1 (816)" is MW in that table, not 816 turbines)."""
    nums = cfg["contradictions"]["numbers"]
    cq, eq = numbers_of(claim, cfg), numbers_of(evidence, cfg)
    cdates = [q["norm"] for q in cq if q["kind"] == "date"]
    cuts = [0] + [m.end() for m in _SENT.finditer(evidence)] + [len(evidence) + 1]
    sent_of = lambda pos: next(i for i in range(len(cuts) - 1) if cuts[i] <= pos < cuts[i + 1])
    edates_by_sent: dict = {}
    for e in eq:
        if e["kind"] == "date":
            edates_by_sent.setdefault(sent_of(e["start"]), []).append(e["norm"])
    items, bound_bad = [], []
    for q in cq:
        if q["kind"] == "date":
            same = [e for e in eq if e["kind"] == "date"]
            ok = any(_date_ok(q["norm"], e["norm"]) for e in same)
            if not same:                  # the evidence names no date: a date is context, not a figure to check
                items.append({"text": q["text"], "kind": "date", "status": "unchecked"})
                continue
        else:
            civ = _iv(q, claim, nums)
            if q["kind"] == "number":      # a bare number agrees with any number of that value
                same = [e for e in eq if e["kind"] != "date"]
                ok = any(_inter(civ, _iv(e, evidence, nums)) or _inter(civ, (e["value"], e["value"])) for e in same)
            else:
                same = [e for e in eq if e["kind"] == q["kind"] and e["norm_unit"] == q["norm_unit"]]
                hits = [e for e in same if _inter(civ, _iv(e, evidence, nums))]
                ok = bool(hits)
                # year binding: every evidence sentence holding this figure is dated, and none with a year of the claim
                # ("19.1 GW by 2023" vs "In 2022 ... 19.1 GW") -> the figure is attributed to the wrong period
                if ok and cdates:
                    ds = [edates_by_sent.get(sent_of(e["start"])) for e in hits]
                    if all(ds) and not any(_date_ok(c, d) for dd in ds for d in dd for c in cdates):
                        bound_bad.append(q["text"])
                if not ok and not strict:  # same written value as a bare / other-noun number ("62 turbines" vs "the 62")
                    bare = [e for e in eq if e["kind"] in ("number", "count") and math_eq(e["value"] * e.get("scale", 1), q["value"] * q.get("scale", 1))]
                    ok = bool(bare)
                    same = same or bare
        status = "matched" if ok else ("mismatched" if same else "absent")
        items.append({"text": q["text"], "kind": q["kind"], "status": status})
    # dates: one unmatched date of several is not a contradiction when another date of the claim matched ("from 2.5 GW
    # in 2022 to 3.8 GW in 2023" against evidence that dates only the 2022 figure): the evidence does not state it (absent)
    if any(i["kind"] == "date" and i["status"] == "matched" for i in items):
        for i in items:
            if i["kind"] == "date" and i["status"] == "mismatched":
                i["status"] = "absent"
    for i in items:
        if i["text"] in bound_bad and i["status"] == "matched":
            i["status"] = "mismatched"; i["note"] = "figure dated differently in the evidence"
    return {"items": items, "mismatched": [i["text"] for i in items if i["status"] == "mismatched"],
            "absent": [i["text"] for i in items if i["status"] == "absent"]}


def math_eq(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _inter(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def normalise_text(text: str, cfg: dict, syn=None) -> str:
    """Every number with a unit rewritten in base units ('1.3 GW' -> '1300 MW', '£1bn' -> '1000000000 GBP'); terminology
    synonyms mapped to their canonical form. This is the text the NLI model sees."""
    syn = syn if syn is not None else synonym_map(cfg["terminology"]["synonyms"])
    qs = [q for q in N.parse(text, cfg) if q["kind"] not in ("number", "count")]   # counts stay as written
    out, last = [], 0
    for q in qs:
        out.append(text[last:q["start"]])
        u = q["norm_unit"]
        v = fmt_number(q["norm_value"])
        out.append(f"{v}{u}" if u == "%" else f"{v} {u}")
        last = q["end"]
    out.append(text[last:])
    return canon_text("".join(out), syn)


# ---- grounding --------------------------------------------------------------------------------------
_WORD = re.compile(r"(?<![.!?:;]\s)(?<!^)\b([A-Za-z][a-z]+)\b")


@lru_cache(maxsize=2)
def _common_words(store: str) -> frozenset | None:
    """Words the corpus writes lowercase at least as often as capitalised, counted away from sentence starts."""
    import json
    from collections import Counter
    path = Path(store)
    if not path.exists():
        return None
    low, cap = Counter(), Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") != "chunk":
                continue
            for txt in sentences(r["text"]):
                for m in _WORD.finditer(txt):
                    w = m.group(1)
                    (cap if w[0].isupper() else low)[w.lower()] += 1
    return frozenset(w for w in low if low[w] >= cap[w])


def common_words(cfg: dict) -> frozenset | None:
    return _common_words(str(Path(cfg["paths"]["index"]) / "store.jsonl"))


def names_of(claim: str, cfg: dict) -> list[str]:
    """Proper names of a claim: PROJECT gazetteer matches, then capitalised words that are not part of a number span (units
    such as MW, GBP). A sentence-initial single word is capitalised anyway: it counts as a name only if the corpus mostly
    writes it capitalised mid-sentence ("Seagreen", "Equinor"; not "Global", "Most"); without a corpus, never."""
    names = [e["text"] for e in rule_entities(claim, cfg) if e["label"] == "PROJECT"]
    nums = [(q["start"], q["end"]) for q in N.parse(claim, cfg)]
    starts = {0} | {m.end() for m in re.finditer(r"[.!?:;]\s+", claim)}
    stop = {w.lower() for w in cfg["retrieval"]["bm25"]["stopword_list"]}
    for m in _CAP.finditer(claim):
        t = re.sub(r"(?:'s|’s)$", "", m.group(0))
        if any(t in n for n in names) or any(a <= m.start() < b for a, b in nums):
            continue
        first = m.start() in starts or claim[:m.start()].strip() == ""
        nxt = claim[m.end():m.end() + 2]
        if first and not t.isupper():  # sentence-initial: a name only if the corpus capitalises it mid-sentence
            common = common_words(cfg)
            if t.lower() in stop or (t.lower() in common if common is not None else not re.match(r"\s[A-Z]", nxt)):
                continue                  # "Global wind ...", "Most UK ...": not names; "Seagreen has ...": a name
        names.append(t)
    return names


def grounding(claim: str, evidence: str, cfg: dict) -> dict:
    am = alias_map(cfg)
    syn = synonym_map(cfg["terminology"]["synonyms"])
    ev = " " + fold(canon_text(evidence, syn)) + " "
    ev_canon = {am[k] for k in am if f" {k} " in ev}
    missing = []
    for n in names_of(claim, cfg):
        k = fold(canon_text(n, syn))
        if not k or f" {k} " in ev or am.get(k) in ev_canon:
            continue
        missing.append(n)
    return {"missing": missing}


# ---- evidence sentences (pipeline: a cited chunk is longer than a quote) -----------------------------
def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def select_premise(claim: str, chunk_text: str, cfg: dict, n: int) -> str:
    return " ".join(premise_sentences(claim, chunk_text, cfg, n))


_REF = re.compile(r"https?://|www\.|^\s*[“\"]")    # reference-list entries: a cited title is not the document's claim


def _word_share(s: str) -> float:
    """Share of lowercase words: prose ~0.4-0.7; table rows, chart axes, reference lists, contents pages < 0.25."""
    toks = s.split()
    return sum(bool(re.fullmatch(r"[a-z][a-z'’-]*[,.;:]?", t)) for t in toks) / len(toks) if toks else 0.0


def premise_sentences(claim: str, chunk_text: str, cfg: dict, n: int) -> list[str]:
    """The n sentences of a chunk most related to the claim (shared content words, plus a bonus for an agreeing number),
    in their original order; only prose sentences (verification.premise_min_word_share). Passed to NLI as separate evidence items: the small cross-encoder calls a verbatim sentence
    'neutral' once two unrelated sentences are glued to it (probe: entailment 0.997 alone, 0.001 in a 3-sentence premise)."""
    from ..retrieval.bm25 import tokenize
    stop = {w.lower() for w in cfg["retrieval"]["bm25"]["stopword_list"]}
    cw = set(tokenize(claim, stop))
    cn = {round(q["norm_value"], 6) for q in N.parse(claim, cfg)}
    allsents = sentences(chunk_text)
    prose = [i for i, x in enumerate(allsents) if is_prose(x, cfg)]          # may be empty (a table)
    scored = []
    for i in prose:
        sw = set(tokenize(allsents[i], stop))
        sc = len(cw & sw) / (len(cw) or 1) + 0.5 * bool(cn & {round(q["norm_value"], 6) for q in N.parse(allsents[i], cfg)})
        scored.append((sc, -i, i))
    keep = sorted(i for _, _, i in sorted(scored, reverse=True)[:n])
    return [with_context(allsents, i, cfg) for i in keep]


def is_prose(sentence: str, cfg: dict) -> bool:
    share = float(cfg["verification"].get("premise_min_word_share", 0.0))
    return _word_share(sentence) >= share and not _REF.search(sentence)


def with_context(allsents: list[str], i: int, cfg: dict) -> str:
    """Sentence i, preceded by up to verification.premise_context earlier prose sentences of the same chunk (the subject of
    "The wind farm will be fitted with 277 turbines" is named one sentence earlier)."""
    k = int(cfg["verification"].get("premise_context", 0))
    prev = [x for x in allsents[max(0, i - k):i] if is_prose(x, cfg)] if k else []
    return " ".join(prev + [allsents[i]])


_NUMTOK = re.compile(r"[\d.,%()+\-–]+")


def inference_sentence(claim: str, chunk_texts: list[str], cfg: dict) -> str | None:
    """The one evidence sentence an inference relies on, or None (then the claim is dropped, not inferred).
    The sentence must be prose by the premise rule (no table row, chart, reference: is_prose), must not be a chunk-boundary
    fragment (starts lowercase, e.g. "by 4.6 GW (+3.2%) ..." whose subject is in the previous chunk), must not open with a
    run of chart numbers glued to prose ("543 525 54 397 ... Italy installed ..."), and must hold EVERY number of the claim,
    dates included, with the same kind and unit (strict: no bare-number equivalence)."""
    for t in chunk_texts:
        for sent in sentences(t):
            head = sent.lstrip(" “\"'(•-")
            if not head or head[0].islower() or not is_prose(sent, cfg):
                continue
            toks = sent.split()
            if len(toks) >= 4 and all(_NUMTOK.fullmatch(x) for x in toks[:4]):
                continue
            m = match_numbers(claim, sent, cfg, strict=True)
            if all(i["status"] == "matched" for i in m["items"]):
                return sent
    return None


def chunk_item(claim: str, chunk_texts: list[str], cfg: dict) -> tuple[str, list[str], str]:
    """(claim, NLI premises, context) for a claim checked against whole chunks: the pipeline (cited chunks) and the
    chunk setting of the verifier evaluation."""
    n = int(cfg["verification"]["premise_sentences"])
    return claim, [x for t in chunk_texts for x in premise_sentences(claim, t, cfg, n)], " ".join(chunk_texts)


def quote_item(claim: str, quotes: list[str], chunk_texts: list[str | None], cfg: dict) -> tuple[str, list[str], str]:
    """(claim, premises, context) for the quote setting: the quotes as given; with verification.premise_context > 0 each
    quote is preceded by the prose sentence(s) before it in its chunk (when the chunk is known)."""
    k = int(cfg["verification"].get("premise_context", 0))
    prem = []
    for q, t in zip(quotes, chunk_texts):
        if not k or not t:
            prem.append(q); continue
        allsents = sentences(t)
        head = _key(q)[:40]
        idx = next((i for i, x in enumerate(allsents) if head and head in _key(x)), None)
        if idx is None:                                    # quote starts inside a sentence that spans a split point
            idx = next((i for i in range(1, len(allsents)) if head in _key(allsents[i - 1] + " " + allsents[i])), None)
        prev = [x for x in allsents[max(0, idx - k):idx] if is_prose(x, cfg)] if idx else []
        prem.append(" ".join(prev + [q]))
    return claim, prem, " ".join(prem)


def _key(text: str) -> str:
    return fold(text.replace("'", "").replace("’", ""))


# ---- the verifier ------------------------------------------------------------------------------------
@dataclass
class Verdict:
    label: str
    features: dict = field(default_factory=dict)
    variant: str = "full"


class Verifier:
    def __init__(self, cfg: dict, nli_fn=None, thresholds: Thresholds | None = None):
        self.cfg = cfg
        self._nli = nli_fn
        self.th = thresholds or Thresholds.from_cfg(cfg)
        self.syn = synonym_map(cfg["terminology"]["synonyms"])

    def nli(self, pairs: list[tuple[str, str]]) -> list[dict]:
        if not pairs:
            return []
        if self._nli is None:
            from ..nlu.nli import nli_batch
            return nli_batch(pairs, self.cfg)
        return self._nli(pairs)

    def features_batch(self, items: list[tuple]) -> list[dict]:
        """items: (claim, [evidence texts]) or (claim, [evidence texts], context). NLI premises are the evidence texts and
        their concatenation (one batch, raw and normalised). Numbers are checked against the evidence texts (a figure must
        sit in a sentence NLI sees, with its year); names against `context` when given (the whole cited chunk: the
        subject is often named a few sentences earlier), else the evidence texts."""
        plans, pairs = [], []
        for it in items:
            claim, ev = it[0], it[1]
            prem = list(ev) + ([" ".join(ev)] if len(ev) > 1 else [])
            ctx = it[2] if len(it) > 2 and it[2] else " ".join(ev)
            joined = " ".join(ev) if ev else ctx        # no prose premise (a table): figures are checked in the table
            p = {"raw": [], "norm": []}
            hyp_n = normalise_text(claim, self.cfg, self.syn)
            for pr in prem:
                p["raw"].append(len(pairs)); pairs.append((pr, claim))
                p["norm"].append(len(pairs)); pairs.append((normalise_text(pr, self.cfg, self.syn), hyp_n))
            plans.append((claim, joined, ctx, p))
        scores = self.nli(pairs)
        out = []
        for claim, joined, ctx, p in plans:
            f = {}
            for mode in ("raw", "norm"):
                sc = [scores[i] for i in p[mode]] or [{"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}]
                f[f"entail_{mode}"] = max(s["entailment"] for s in sc)
                f[f"contra_{mode}"] = sc[-1]["contradiction"]          # concatenation (or the single item)
                f[f"argmax_{mode}"] = max(sc[-1], key=sc[-1].get)
            f["numbers"] = match_numbers(claim, joined, self.cfg, strict=not ev)
            f["grounding"] = grounding(claim, ctx, self.cfg)
            out.append(f)
        return out

    def decide(self, f: dict, th: Thresholds | None = None, v: Variant = Variant()) -> str:
        th = th or self.th
        mode = "norm" if v.normalise else "raw"
        e, c = f[f"entail_{mode}"], f[f"contra_{mode}"]
        bad = v.numeric and bool(f["numbers"]["mismatched"])
        absent = v.numeric and bool(f["numbers"]["absent"])
        grounded = (not v.grounding) or not f["grounding"]["missing"]
        if (bad and c >= th.contradict_numeric) or c >= th.contradict:
            return "contradicted"
        if e >= th.support and not bad and not absent and grounded:
            return "supported"
        return "unsupported"

    def verify_batch(self, items: list[tuple], v: Variant = Variant()) -> list[Verdict]:
        feats = self.features_batch(items)
        return [Verdict(self.decide(f, v=v), f, v.name) for f in feats]

    def is_inference(self, f: dict, th: Thresholds | None = None) -> bool:
        """Grounded but not entailed: every number matched, every name found, no contradiction signal."""
        th = th or self.th
        return not f["numbers"]["mismatched"] and not f["numbers"]["absent"] and not f["grounding"]["missing"] \
            and f["contra_norm"] < th.contradict


# ---- grid search (dev only) --------------------------------------------------------------------------
def grid(cfg: dict) -> dict:
    g = cfg["verification"]["tuning"]["grid"]
    rng = lambda a: [round(a[0] + i * a[2], 4) for i in range(int(round((a[1] - a[0]) / a[2])) + 1)]
    return {k: rng(v) for k, v in g.items()}


def tune(verifier: Verifier, feats: list[dict], gold: list[str], v: Variant, metric) -> tuple[Thresholds, float]:
    """Exhaustive search over verification.tuning.grid; ties -> closest to the 0.5 prior (sum of |t - 0.5|)."""
    gr = grid(verifier.cfg)
    best = None
    for s in gr["support"]:
        for c in gr["contradict"]:
            for cn in (gr["contradict_numeric"] if v.numeric else [1.01]):
                th = Thresholds(s, c, cn)
                score = metric(gold, [verifier.decide(f, th, v) for f in feats])
                key = (round(score, 9), -(abs(s - .5) + abs(c - .5) + (abs(cn - .5) if v.numeric else 0)))
                if best is None or key > best[0]:
                    best = (key, th, score)
    return best[1], best[2]
