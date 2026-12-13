"""Atomic claims and normalised numbers (T09; T10 reuses them for coverage and numeric checks).

A claim is one T04 QUANTITY / PERCENT in one sentence, with the slots needed to compare it with another claim:
  value      base units (T04 norm_value: MW, MWh, %) plus the interval its written precision allows
  subject    the named entity (T04 canonical name) nearest to the value in its sentence, if any
  qualifiers scope words next to the value (onshore, gross, installed, expected ...; config contradictions.scope_groups)
  period     a year, a month or a year range read from the claim's OWN sentence (ingest.dates rules, plus its optional rules);
             a sentence without a date but in the present tense ("today", "is now") is read as of its document's date;
             chunk.period is used only if config claim_period.use_chunk_period says so
Nothing here knows a document or chunk id: it works on any chunk that went through T04 enrichment.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

from ..ingest.dates import period_ranges, period_year_spans
from .multihop import sentences

NAMED = ("ORG", "GPE", "PROJECT", "PER")
_NUMTOK = re.compile(r"\d[\d.,]*")
_NUM = re.compile(r"\d[\d.,\s  ]*\d|\d")
_WS = re.compile(r"\s+")
INF = float("inf")


# ---- numbers --------------------------------------------------------------------------------------
def written_decimals(text: str, value: float) -> int:
    """Digits written after the decimal mark of the number in `text` ('1.9 GW' -> 1, '1,386 MW' -> 0, '2 382 GW' -> 0).
    `value` is what T04 read: a '.' or ',' that T04 took as a thousands separator is not a decimal mark."""
    m = _NUM.search(text)
    tok = re.sub(r"[\s  ]", "", m.group(0)) if m else ""
    for mark in (".", ","):
        if mark in tok:
            after = tok.rsplit(mark, 1)[1]
            other = "," if mark == "." else "."
            try:
                parsed = float(tok.replace(other, "").replace(mark, "."))
            except ValueError:
                return 0
            if abs(parsed - value) <= 1e-9 * max(1.0, abs(value)):
                return len(after)
    return 0


def base_number(q: dict) -> float:
    return float(q["norm_value"]) if q.get("norm_value") is not None else float(q["value"])


def base_unit(q: dict) -> str:
    return q.get("norm_unit") or q.get("unit") or ("%" if q["label"] == "PERCENT" else "")


def fmt_number(v: float) -> str:
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.6f}".rstrip("0").rstrip(".")


def base_text(q: dict) -> str:
    """'1.3 GW' -> '1300 MW', '17%' -> '17%'; the string NLI sees. Counts stay as written ('95 contracts'): their base unit is
    a singular noun, which would only make the sentence ungrammatical."""
    if q.get("kind") == "count":
        return q["text"]
    u = base_unit(q)
    return f"{fmt_number(base_number(q))}{u}" if u == "%" else f"{fmt_number(base_number(q))} {u}".strip()


def bound_of(text: str, start: int, bounds: dict) -> str | None:
    """'lower' ('over 30 GW'), 'upper' ('almost 2 GW') or 'approx' ('about 5 MW') from the words just before the value."""
    before = _WS.sub(" ", text[max(0, start - 30):start]).lower().rstrip(" (")
    best, kind = 0, None
    for k, words in bounds.items():
        for w in words:
            if before.endswith(w.lower()) and len(w) > best and (len(before) == len(w) or not before[-len(w) - 1].isalpha()):
                best, kind = len(w), k
    return kind


def interval(q: dict, bound: str | None, nums: dict) -> tuple[float, float]:
    """The values a written quantity stands for, in base units: +-half a unit of its last written digit, one-sided for
    'over' / 'almost', +-approx_rel for 'around', plus rel_tol."""
    v = base_number(q)
    value = float(q["value"]) if q.get("value") else 0.0
    scale = v / value if value else 1.0
    half = 0.5 * 10 ** (-written_decimals(q["text"], value)) * abs(scale)
    lo, hi = v - half, v + half
    if bound == "approx":
        r = float(nums["approx_rel"]) * abs(v)
        lo, hi = min(lo, v - r), max(hi, v + r)
    elif bound == "lower":
        hi = INF
    elif bound == "upper":
        lo = -INF
    r = float(nums.get("rel_tol", 0.0)) * abs(v)
    return lo - r, hi + r


# ---- terminology / canonical forms -----------------------------------------------------------------
def synonym_map(groups: list[list[str]]) -> list[tuple[re.Pattern, str]]:
    """Compiled (pattern, canonical) pairs, longest alias first. Aliases match whole words, case-insensitively."""
    pairs = [(a, g[0]) for g in groups for a in g]
    pairs.sort(key=lambda p: -len(p[0]))
    return [(re.compile(r"(?<![\w-])" + re.escape(a).replace(r"\ ", r"\s+") + r"(?![\w-])", re.I), c) for a, c in pairs]


def canon_text(text: str, syn: list[tuple[re.Pattern, str]]) -> str:
    for pat, c in syn:
        text = pat.sub(c, text)
    return text


def canon_name(name: str, syn: list[tuple[re.Pattern, str]]) -> str:
    return _WS.sub(" ", canon_text(name, syn)).strip().lower()


# ---- periods ---------------------------------------------------------------------------------------
_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _dist(a: int, b: int, qs: int, qe: int) -> int:
    return max(a - qe, qs - b, 0)


def claim_period(text: str, qs: int, qe: int, doc_date: str | None, chunk_period: str | None, cfg: dict,
                 rules: dict | None, clause: tuple[int, int] | None = None) -> dict | None:
    """The date or year range that dates the value at [qs, qe) of `text`, read with the dates rules (+ optional rules):
    1. a date in the value's clause (nearest; on a tie the one after the value: "from 370 TWh in 2018 to 489 TWh in 2022"),
    2. else a present-tense clause ("today", "is now") = the document date,
    3. else the nearest date of the sentence, 4. else chunk.period if claim_period.use_chunk_period, 5. else unknown.
    {"start": [y, m|None], "end": [y, None], "text": ..., "src": "sentence" | "doc" | "chunk"} or None."""
    cp = cfg["contradictions"]["claim_period"]
    cs, ce = clause if clause else (0, len(text))
    months = {w.lower() for w in cp["months"]}
    cands = []
    anchors = {k.lower(): int(v) for k, v in cp["anchor_months"].items()}
    lead = "|".join(re.escape(k).replace(r"\ ", r"\s+") for k in sorted(anchors, key=len, reverse=True))
    names = "|".join(sorted(months, key=len, reverse=True))
    for a, b, y in period_year_spans(text, rules, options=cp, doc_date=doc_date):
        look = text[max(0, a - 20):a]
        start, month = a, None
        m = re.search(rf"(?<![A-Za-z0-9])({names})\.?\s+$", look, re.I)
        if m:
            month, start = _MONTHS.get(m.group(1).lower()[:3]), a - len(look) + m.start(1)
        else:                                 # "mid-2023", "end of 2023", "H1 2023": a point inside the year
            m = re.search(rf"(?<![A-Za-z0-9])(?:the\s+)?({lead})[\s-]*$", look, re.I) if anchors else None
            if m:
                month, start = anchors[re.sub(r"\s+", " ", m.group(1).lower())], a - len(look) + m.start(1)
        cands.append((a, {"start": [int(y), month], "end": [int(y), month], "text": text[start:b], "src": "sentence"}, _dist(a, b, qs, qe)))
    for a, b, y1, y2 in period_ranges(text, rules):
        cands.append((a, {"start": [y1, None], "end": [y2, None], "text": text[a:b], "src": "sentence"}, _dist(a, b, qs, qe)))
    pick = lambda cs_: min(cs_, key=lambda c: (c[2], c[0] < qe, c[0]))[1]
    near = [c for c in cands if cs <= c[0] < ce]
    if near:
        return pick(near)
    dy = int(doc_date[:4]) if doc_date and re.match(r"\d{4}", doc_date) else None
    if dy:
        for pat, off in cp.get("relative_years", {}).items():
            if re.search(pat, text[cs:ce], re.I):
                return {"start": [dy + int(off), None], "end": [dy + int(off), None],
                        "text": f"{dy + int(off)} (relative to the document date {doc_date})", "src": "doc"}
    if dy and any(re.search(p, text[cs:ce], re.I) for p in cp["deictic"]):
        return {"start": [dy, None], "end": [dy, None], "text": f"as of the document date ({doc_date})", "src": "doc"}
    if cands:
        return pick(cands)
    if cp.get("use_chunk_period") and chunk_period and re.match(r"\d{4}", chunk_period):
        return {"start": [int(chunk_period[:4]), None], "end": [int(chunk_period[:4]), None], "text": chunk_period, "src": "chunk"}
    return None


def same_period(p: dict | None, q: dict | None) -> bool | None:
    """True / False, or None if either claim is undated. Ranges must match exactly. Within a year, months are compared only
    if both dates come from their own sentences, and a plain year counts as the year's end: "mid-2023" differs from "2023",
    "end of 2023" does not."""
    if p is None or q is None:
        return None
    if p["start"][0] != q["start"][0] or p["end"][0] != q["end"][0]:
        return False
    if p["start"] == p["end"] and q["start"] == q["end"] and p["src"] == q["src"] == "sentence":
        return (p["start"][1] or 12) == (q["start"][1] or 12)
    return True


# ---- claims ----------------------------------------------------------------------------------------
@dataclass
class AtomicClaim:
    chunk_id: str
    doc_id: str
    sentence: str                     # the sentence (a window of it for table runs), whitespace-normalised
    span: tuple[int, int]             # [start, end) of that text in the chunk
    q_span: tuple[int, int]           # the value in the chunk
    raw: str                          # as written: "1,386 MW"
    kind: str                         # power | energy | percent
    value: float                      # base units
    unit: str
    interval: tuple[float, float]
    bound: str | None
    subject: str | None               # canonical name
    mentions: list[str] = field(default_factory=list)
    qualifiers: dict[str, list[str]] = field(default_factory=dict)
    period: dict | None = None
    words: set[str] = field(default_factory=set)       # content words (no numbers), for pairing
    text_norm: str = ""               # the sentence with every quantity in base units and synonyms made canonical (NLI input)
    slots: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("words")
        d["interval"] = [None if math.isinf(x) else x for x in self.interval]
        return d


def window(text: str, s: int, e: int, qs: int, qe: int, max_chars: int) -> tuple[int, int]:
    """Sentence span, or a window of it around the value when the sentence is longer than max_chars (table runs)."""
    if e - s <= max_chars:
        return s, e
    half = max_chars // 2
    a = max(s, min(qs - half, e - max_chars))
    b = min(e, a + max_chars)
    while a > s and not text[a - 1].isspace():
        a += 1
    while b < e and not text[b].isspace():
        b -= 1
    return a, b


_CLAUSE_MARK = re.compile(r"(?<!\d),(?!\d)|[;:\u2013\u2014\u2022]")   # not parentheses: "the UK (29 GW)" is one clause


def clause_span(text: str, a: int, b: int, qs: int, qe: int) -> tuple[int, int]:
    """The clause of text[a:b] around the value at [qs, qe): between the nearest commas (not inside a number), semicolons,
    colons, dashes or bullets. Long run-on sentences (PDF tables, figure captions) are made of several."""
    left = [m.end() for m in _CLAUSE_MARK.finditer(text, a, qs)]
    right = _CLAUSE_MARK.search(text, qe, b)
    return (left[-1] if left else a), (right.start() if right else b)


_YEARTOK = re.compile(r"(?:19|20)\d\d")


def _residue(text: str, s: int, e: int, qs: list[dict], max_ratio: float) -> bool:
    """Chart / table run-on: more than max_ratio of the tokens are bare numbers, i.e. neither a year nor part of a quantity."""
    toks = list(re.finditer(r"\S+", text[s:e]))
    bare = sum(bool(_NUMTOK.fullmatch(m.group(0).strip("(),;%.")))
               and not _YEARTOK.fullmatch(m.group(0).strip("(),;%."))
               and not any(q["start"] <= s + m.start() < q["end"] for q in qs) for m in toks)
    return bool(toks) and bare / len(toks) > max_ratio


def _kind(e: dict) -> str | None:
    return "percent" if e["label"] == "PERCENT" else e.get("kind")


def _match(word: str, entry: str) -> bool:
    return word.startswith(entry[:-1]) if entry.endswith("*") else word == entry


def _qualifiers(text: str, base: int, own: tuple[int, int], others: list[tuple[int, int]], cfg: dict,
                label: tuple[int, int] | None = None) -> dict[str, list[str]]:
    """Scope words that qualify this value: the words of its label (`label` = text span between the previous value and this
    one, for table-like runs), else those within scope_window_chars that are not nearer to another value of the sentence."""
    win = int(cfg["contradictions"]["scope_window_chars"])
    out: dict[str, set[str]] = {}
    for m in re.finditer(r"[A-Za-z][A-Za-z-]*", text):
        a, b = base + m.start(), base + m.end()
        if label is not None:
            if not (label[0] <= a and b <= label[1]):
                continue
        else:
            d = _dist(a, b, *own)
            if d > win or any(_dist(a, b, *o) < d or (_dist(a, b, *o) == d and o[0] > own[0]) for o in others):
                continue
        w = m.group(0).lower()
        for g, entries in cfg["contradictions"]["scope_groups"].items():
            for ent in entries:
                if _match(w, ent.lower()):
                    out.setdefault(g, set()).add(ent.lower())
    return {g: sorted(v) for g, v in out.items()}


def claims_in_chunk(chunk: dict, doc: dict | None, cfg: dict, stop: set[str] | None = None) -> list[AtomicClaim]:
    """All atomic claims of one enriched chunk ({chunk_id, doc_id, text, entities, period}); doc = {date, ...}."""
    from ..retrieval.bm25 import tokenize
    cc = cfg["contradictions"]
    syn = synonym_map(cfg["terminology"]["synonyms"])
    stop = stop if stop is not None else {w.lower() for w in cfg["retrieval"]["bm25"]["stopword_list"]}
    rules = cfg["dates"]["period"]
    doc_date = (doc or {}).get("date")
    text, ents = chunk["text"], chunk.get("entities") or []
    out = []
    for s, e in sentences(text):
        inside = [x for x in ents if "start" in x and s <= x["start"] < e]
        qs = [x for x in inside if x["label"] in ("QUANTITY", "PERCENT") and _kind(x) and x.get("value") is not None]
        if not qs or len(qs) > int(cc["claims"]["max_quantities"]):
            continue
        if _residue(text, s, e, qs, float(cc["claims"]["max_number_ratio"])):
            continue                                       # chart / table residue
        mentions = [(x.get("norm") or x["text"], x["start"], x["end"]) for x in inside if x["label"] in NAMED]
        for q in qs:
            a, b = window(text, s, e, q["start"], q["end"], int(cc["claims"]["max_sentence_chars"]))
            sent = _WS.sub(" ", text[a:b]).strip()
            ca, cb = clause_span(text, a, b, q["start"], q["end"])
            near = [(m, st, en) for m, st, en in mentions if ca <= st < cb] or [(m, st, en) for m, st, en in mentions if a <= st < b]
            subject = None
            if near:
                key = lambda m: (q["start"] - m[2], 0) if q["start"] >= m[2] else (m[1] - q["end"], 1)
                subject = canon_name(min(near, key=key)[0], syn)
            ctx = text[a:b]
            period = claim_period(ctx, q["start"] - a, q["end"] - a, doc_date, chunk.get("period"), cfg, rules,
                                  clause=(max(ca, a) - a, min(cb, b) - a))
            bound = bound_of(text, q["start"], cc["numbers"]["bounds"])
            label = None
            if len(qs) >= int(cc["claims"]["label_first_min_values"]) and e - s > int(cc["claims"]["max_sentence_chars"]):
                # a long run of "label value label value" (table, figure caption): a label precedes its value
                prev = max([x["end"] for x in qs if x["end"] <= q["start"] and x["end"] >= a] or [a])
                label = (max(prev, q["start"] - int(cc["claims"]["label_chars"])), q["start"])
            quals = _qualifiers(ctx, a, (q["start"], q["end"]), [(x["start"], x["end"]) for x in qs if x is not q and (_kind(q) == "percent" or _kind(x) != "percent")
                                      and a <= x["start"] < b], cfg, label)      # a share does not take a qualifier from a total
            norm = canon_text(_rewrite(text, a, b, [x for x in qs if a <= x["start"] < b]), syn)
            out.append(AtomicClaim(
                chunk_id=chunk["chunk_id"], doc_id=chunk["doc_id"], sentence=sent, span=(a, b), q_span=(q["start"], q["end"]),
                raw=q["text"], kind=_kind(q), value=base_number(q), unit=base_unit(q), interval=interval(q, bound, cc["numbers"]),
                bound=bound, subject=subject, mentions=sorted({canon_name(m, syn) for m, _, _ in near}),
                qualifiers=quals, period=period,
                words={w for w in tokenize(_WS.sub(" ", text[label[0]:label[1]]) if label and text[label[0]:label[1]].strip() else sent, stop)
                       if not re.fullmatch(r"[\d.,]+", w)},
                text_norm=_WS.sub(" ", norm).strip(),
                slots={"decimals": written_decimals(q["text"], float(q["value"])), "label": q["label"]}))
    return out


def _rewrite(text: str, a: int, b: int, qs: list[dict]) -> str:
    """text[a:b] with every quantity written in base units."""
    out, pos = [], a
    for q in sorted(qs, key=lambda x: x["start"]):
        out.append(text[pos:q["start"]])
        out.append(base_text(q))
        pos = q["end"]
    out.append(text[pos:b])
    return "".join(out)


def to_chunk(rec: dict) -> dict:
    """A store/corpus record (type chunk) as claims_in_chunk expects it."""
    return {k: rec.get(k) for k in ("chunk_id", "doc_id", "text", "entities", "period")}
