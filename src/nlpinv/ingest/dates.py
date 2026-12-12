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


def extract_period(text: str) -> str | None:
    """Most frequent quarter if any quarter is mentioned, else most frequent year, else None."""
    q = Counter(extract_quarters(text))
    if q:
        return q.most_common(1)[0][0]
    y = Counter(extract_years(text))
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
