"""Regex date/period extraction (years 1990-2035 and quarters)."""
from __future__ import annotations

import re
from collections import Counter

_YEAR = re.compile(r"(?<![\d.,-])(19[9]\d|20[0-3]\d)(?![\d]|,\d|\.\d)")
_Q_AFTER = re.compile(r"\bQ([1-4])\s*[-/ ]?\s*(?:of\s+)?(19[9]\d|20[0-3]\d)\b", re.I)
_Q_BEFORE = re.compile(r"\b(19[9]\d|20[0-3]\d)\s*[-/ ]?\s*Q([1-4])\b", re.I)
_ISO = re.compile(r"\b(19[9]\d|20[0-3]\d)-(0[1-9]|1[0-2])(?:-(0[1-9]|[12]\d|3[01]))?\b")


def extract_years(text: str) -> list[str]:
    return _YEAR.findall(text)


def extract_quarters(text: str) -> list[str]:
    out = [f"{y}-Q{q}" for q, y in _Q_AFTER.findall(text)]
    out += [f"{y}-Q{q}" for y, q in _Q_BEFORE.findall(text)]
    return out


_YEAR_ANY = r"(?:19[9]\d|20[0-3]\d)"
_RANGE_END = r"(?:19|20)\d\d"  # a range may end past the extracted 1990-2039 window ("2031-2040")
_WORD = re.compile(r"[A-Za-z]+|\d[\d.,%]*")  # numbers are tokens too: "to 14% in 2023" is not "to ... 2023"
_CLAUSE_END = re.compile(r"[.;:!?,()\n]")  # cue search never crosses these


def _phrase_re(words) -> str:
    return "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in sorted(words, key=len, reverse=True))


def _range_spans(text: str, rules: dict) -> list[tuple[int, int]]:
    """Spans of year ranges: '2023-2027', '2023-27', '2023 to 2027', 'between 2023 and 2027'. A two-digit end counts
    only if it is later than the start ('2023-27' yes, the ISO month in '2023-05' no)."""
    conn = _phrase_re(w for w in rules["range_connectors"] if w.isalpha() or " " in w)
    dash = "".join(re.escape(w) for w in rules["range_connectors"] if not (w.isalpha() or " " in w))
    sep = rf"\s*[{dash}]\s*" + (rf"|\s+(?:{conn})\s+" if conn else "")
    pats = [rf"(?<![\d.,])({_YEAR_ANY})(?:{sep})({_RANGE_END}|\d{{2}})(?![\d])"]
    for lead in rules.get("range_between", []):
        pats.append(rf"\b{_phrase_re([lead[0]])}\s+({_YEAR_ANY})\s+{_phrase_re([lead[1]])}\s+({_RANGE_END})(?![\d])")
    spans = []
    for pat in pats:
        for m in re.finditer(pat, text, re.I):
            a, b = m.group(1), m.group(2)
            end = int(b) if len(b) == 4 else int(a[:2] + b)
            if end > int(a):
                spans.append((m.start(), m.end()))
    return spans


def _citation_spans(text: str, rules: dict) -> list[tuple[int, int]]:
    """Spans of citation years. (1) After a `source_prefixes` label ("Source:", also mid-line as in PDF figure
    captions): every parenthesised group up to the end of that line, at most `source_max_chars` on ("Wood Mackenzie
    (2024)", "NYSERDA (2019, 2023b)"). Unparenthesised years there (figure axis labels) are kept. (2) After a
    `citation_leads` phrase ("et al."): the parenthesised group or the bare year that follows ("et al. (2023)",
    "et al., 2023"). Other parenthesised years ("Europe (2023)") are kept."""
    spans = []
    cap = int(rules.get("source_max_chars", 200))
    for p in rules.get("source_prefixes", []):
        for m in re.finditer(re.escape(p), text):
            nl = text.find("\n", m.end())
            stop = min(len(text) if nl < 0 else nl, m.end() + cap)
            spans += [(m.end() + g.start(), m.end() + g.end()) for g in re.finditer(r"\([^()\n]*\)", text[m.end():stop])]
    for lead in rules.get("citation_leads", []):
        pat = re.escape(lead.rstrip(".")) + rf"\.?,?\s*(\([^()\n]{{0,60}}\)|{_YEAR_ANY}[a-z]?)"
        spans += [(m.start(1), m.end(1)) for m in re.finditer(pat, text)]
    return spans


def _comparison_before(text: str, start: int, rules: dict) -> bool:
    """Year right after a comparison/baseline phrase ("vs 1990", "compared to 1990 levels", "baseline 2019")."""
    words = rules.get("comparison_before")
    if not words:
        return False
    return re.search(rf"(?<![A-Za-z])(?:{_phrase_re(words)})\s+$", text[max(0, start - 40):start], re.I) is not None


def _has_cue(text: str, start: int, end: int, rules: dict) -> bool:
    """Target/forecast cue before the year ('by 2030', 'expected in 2025', 'target for the end of 2030') with only
    `cue_fillers` in between, or after it ('2030 targets', '2030 climate and energy targets') within `cue_after_window`
    words. Neither direction crosses clause punctuation."""
    before = _CLAUSE_END.split(text[max(0, start - 120):start])[-1].lower()
    words = _WORD.findall(before)
    cues_b = [tuple(c.lower().split()) for c in rules["cue_before"]]
    fillers = {w.lower() for w in rules["cue_fillers"]}
    i = len(words)
    while True:
        if any(n <= i and tuple(words[i - n:i]) == c for c in cues_b for n in [len(c)]):
            return True
        if i == 0 or words[i - 1] not in fillers:
            break
        i -= 1
    after = _CLAUSE_END.split(text[end:end + 120])[0].lower()
    window = _WORD.findall(after)[: int(rules["cue_after_window"]) + 1]
    return bool(set(window) & {w.lower() for w in rules["cue_after"]})


def _keep(text: str, start: int, end: int, ranges, rules: dict | None) -> bool:
    if rules is None:
        return True
    if any(a <= start < b for a, b in ranges):
        return False
    return not (_comparison_before(text, start, rules) or _has_cue(text, start, end, rules))


def _ignored_spans(text: str, rules: dict | None) -> list[tuple[int, int]]:
    return _range_spans(text, rules) + _citation_spans(text, rules) if rules else []


def period_years(text: str, rules: dict | None, pattern: re.Pattern = _YEAR) -> list[str]:
    """Years (group 1 of `pattern`) that count as a period under `rules`, in text order. Years in ranges, target/forecast
    phrases, citations and after a comparison phrase are left out; with rules=None every year is kept. Shared by chunk
    periods (extract_period) and the router's question years, so documents and questions read years the same way."""
    spans = _ignored_spans(text, rules)
    return [m.group(1) for m in pattern.finditer(text) if _keep(text, m.start(1), m.end(1), spans, rules)]


def extract_period(text: str, rules: dict | None = None) -> str | None:
    """Most frequent quarter if any quarter is mentioned, else most frequent year, else None.

    With `rules` (config `dates.period`), years inside ranges, in target/forecast phrases, in source/"et al." citations
    and right after a comparison phrase are ignored; if every year is ignored the result is None (callers fall back to
    the document date). Without rules: plain counting."""
    spans = _ignored_spans(text, rules)
    q = Counter(f"{m.group(2)}-Q{m.group(1)}" for m in _Q_AFTER.finditer(text)
                if _keep(text, m.start(), m.end(), spans, rules))
    q.update(f"{m.group(1)}-Q{m.group(2)}" for m in _Q_BEFORE.finditer(text)
             if _keep(text, m.start(), m.end(), spans, rules))
    if q:
        return q.most_common(1)[0][0]
    y = Counter(period_years(text, rules))
    return y.most_common(1)[0][0] if y else None


def normalise_date(value: str | None) -> str | None:
    """Accept 'YYYY', 'YYYY-MM', 'YYYY-MM-DD' (anything longer is truncated); else None."""
    if not value:
        return None
    m = _ISO.search(str(value))
    if m:
        y, mo, d = m.groups()
        return f"{y}-{mo}-{d}" if d else f"{y}-{mo}"
    y = _YEAR.search(str(value))
    return y.group(1) if y else None


MAX_PUB_YEAR = 2026  # data retrieved Dec 2026: later years in text are targets/forecasts, not publication dates


def doc_date(pub_date: str | None, text: str = "") -> str | None:
    """Prefer the provenance log's pub_date; otherwise the first ISO date, else the most frequent year <= MAX_PUB_YEAR
    in the first 3000 chars (a guess: fill pub_date in data/sources.csv for reliable dates)."""
    d = normalise_date(pub_date)
    if d:
        return d
    head = text[:3000]
    m = _ISO.search(head)
    if m:
        return normalise_date(m.group(0))
    years = Counter(y for y in extract_years(head) if int(y) <= MAX_PUB_YEAR)
    return years.most_common(1)[0][0] if years else None
