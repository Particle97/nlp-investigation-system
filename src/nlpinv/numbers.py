"""Shared number parser (T10; used by T04 NER rules and the T10 verifier): numbers with their unit, normalised.

parse(text, cfg) -> list of spans, left to right, overlaps resolved (longest span first, then kind priority):
  {"label", "kind", "start", "end", "text", "value", "scale", "unit", "norm_value", "norm_unit"}
  label      QUANTITY (unit-bearing kinds), PERCENT, or NUMBER (a bare number: verifier only, never stored by NER)
  value      the number as written ("2.4" in "GBP 2.4 billion"); scale = the word multiplier (1e9) or 1
  norm_value value in the base unit; norm_unit the base unit; interval arithmetic uses norm_value / value as the scale
Kinds and base units:
  power MW | energy MWh | percent % | pp (percentage points) | currency GBP/USD/EUR (no exchange: the code is the unit)
  price <CUR>/MWh, <CUR>/MW, <CUR>/MW-year | length m | area km2 | voltage kV
  count <noun> ("12 turbines", "1.2 million homes": the noun from numbers.count_nouns, singular) | number (bare)
Rules worth knowing:
  "m" after a number is million only right after a currency ("£5m", "GBP 5m"); otherwise metres ("5 m", "58.6 m").
  Years (a plain 4-digit 1900-2100 without unit) are not numbers here: DATE rules own them; a year right before a currency
  ("2022 USD", "2023$/MWh") is a price base, not an amount. A number followed by a power/energy unit is never a currency
  amount ("USD 42.3kW" in a table row is 42.3 kW).
  A bare number right after a label word ("Round 4", "Figure 31", "Task 25") or inside a word ("CO2", "Q4") is skipped.
All word lists live in config.yaml (`numbers.*`). Pure functions; no model, no downloads.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"  # 1,234 | 1 234 | 1234.5
SEP = r"[\s\u00a0\-\u2010-\u2013]{0,2}"
_POWER = r"MW|GW|kW|TW|(?i:megawatts?|gigawatts?|kilowatts?|terawatts?)"
_ENERGY = r"TWh|GWh|MWh|kWh|(?i:terawatt[\s-]hours?|gigawatt[\s-]hours?|megawatt[\s-]hours?|kilowatt[\s-]hours?)"
UNIT_BASE = {  # canonical symbol -> (factor to base unit, base unit, kind)
    "kW": (1e-3, "MW", "power"), "MW": (1.0, "MW", "power"), "GW": (1e3, "MW", "power"), "TW": (1e6, "MW", "power"),
    "kWh": (1e-3, "MWh", "energy"), "MWh": (1.0, "MWh", "energy"), "GWh": (1e3, "MWh", "energy"),
    "TWh": (1e6, "MWh", "energy")}
_WORD_UNIT = {"kilowatt": "kW", "megawatt": "MW", "gigawatt": "GW", "terawatt": "TW",
              "kilowatt-hour": "kWh", "megawatt-hour": "MWh", "gigawatt-hour": "GWh", "terawatt-hour": "TWh"}
_LENGTH = {"km": 1000.0, "kilometre": 1000.0, "kilometer": 1000.0, "mile": 1609.344, "m": 1.0, "metre": 1.0, "meter": 1.0,
           "ft": 0.3048, "feet": 0.3048, "foot": 0.3048}
_AREA = {"km2": 1.0, "km²": 1.0, "square kilometre": 1.0, "square kilometer": 1.0, "sq km": 1.0, "acre": 0.00404686,
         "hectare": 0.01, "square mile": 2.589988}
_DENOM = {"mwh": (1.0, "MWh"), "kwh": (1e3, "MWh"), "gwh": (1e-3, "MWh"), "mw": (1.0, "MW"), "kw": (1e3, "MW"),
          "kw-year": (1e3, "MW-year"), "kw-yr": (1e3, "MW-year"), "mw-year": (1.0, "MW-year"),
          "megawatt-hour": (1.0, "MWh"), "megawatthour": (1.0, "MWh"), "kilowatt-hour": (1e3, "MWh")}
PRIORITY = {"price": 0, "currency": 1, "power": 2, "energy": 2, "percent": 3, "pp": 3, "area": 4, "length": 5,
            "voltage": 5, "count": 6, "number": 9}
_YEAR = re.compile(r"(?:19|20)\d\d")


def to_float(s: str) -> float:
    return float(re.sub(r"[,\s\u00a0\u202f]", "", s))


def _num(v: float) -> str:
    return ("%f" % v).rstrip("0").rstrip(".")


def _alt(words) -> str:
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


def _key(cfg: dict) -> str:
    return json.dumps(cfg.get("numbers", {}), sort_keys=True, default=str)


@lru_cache(maxsize=4)
def _compiled(key: str) -> dict:
    nc = json.loads(key)
    scales = {k.lower(): float(v) for k, v in nc.get("scales", {}).items()}
    cur_alias = {}
    for code, aliases in nc.get("currencies", {}).items():
        for a in list(aliases) + [code]:
            cur_alias[a.lower()] = code
    minor = {k.lower(): (v[0], float(v[1])) for k, v in nc.get("minor_units", {}).items()}   # cents -> (USD, 0.01)
    sym = [a for a in cur_alias if not a.isalpha()]               # £ $ € US$
    words = [a for a in cur_alias if a.isalpha()]                 # gbp usd eur pounds dollars euros
    nouns = nc.get("count_nouns", [])
    gap = int(nc.get("count_max_gap_words", 1))
    scale_re = rf"(?:{SEP}(?P<scale>{_alt(scales)})(?![A-Za-z]))?"
    cur_scale = rf"(?:{SEP}(?P<scale>{_alt(list(scales) + ['m'])})(?![A-Za-z]))?"   # 'm' = million only after a currency
    den = rf"\s?(?:/|per)\s?(?P<den>{_alt(list(_DENOM) + ['MWh', 'kWh', 'GWh', 'MW', 'kW'])})(?![A-Za-z])"
    pre = rf"(?P<cur>{_alt(sym)}|(?i:{_alt(words)})(?=[\s\u00a0\d]))\s?"
    post = rf"\s?(?P<cur>(?i:{_alt(words + list(minor))})(?![A-Za-z])|{_alt(sym)})"
    noun_alt = _alt(nouns + [n + "s" for n in nouns] + [n + "es" for n in nouns] + [n[:-1] + "ies" for n in nouns if n.endswith("y")])
    rx = {
        "price": [re.compile(rf"(?<![\w.,]){pre}(?P<num>{NUM}){scale_re}{den}", re.I),
                  re.compile(rf"(?<![\w.,$£€])(?P<num>{NUM}){scale_re}{post}{den}", re.I)],
        "currency": [re.compile(rf"(?<![\w.,]){pre}(?P<num>{NUM})(?!\d|[.,]\d){cur_scale}(?!{SEP}(?:{_ENERGY}|{_POWER})(?![\w]))"),
                     re.compile(rf"(?<![\w.,$£€])(?P<num>{NUM}){scale_re}{post}")],
        "powerenergy": [re.compile(rf"(?<![\w.,])(?P<num>{NUM}){SEP}(?P<unit>{_ENERGY}|{_POWER})(?![\w])")],
        "percent": [re.compile(rf"(?<![\w.,])(?P<num>{NUM}){SEP}(?P<unit>%|(?i:per\s?cent|percent))(?![\w])")],
        "pp": [re.compile(rf"(?<![\w.,])(?P<num>{NUM}){SEP}(?P<unit>(?i:percentage\s+points?)|pp|p\.p\.)(?![\w])")],
        "area": [re.compile(rf"(?<![\w.,])(?P<num>{NUM}){SEP}(?P<unit>km2|km²|(?i:square\s+kilomet(?:re|er)s?|sq\.?\s?km|acres?|hectares?|square\s+miles?))(?![\w²])")],
        "length": [re.compile(rf"(?<![\w.,])(?P<num>{NUM}){SEP}(?P<unit>km|(?i:kilomet(?:re|er)s?|miles?|met(?:re|er)s?|feet|foot)|m|ft)(?![\w²])")],
        "voltage": [re.compile(rf"(?<![\w.,])(?P<num>{NUM}){SEP}(?P<unit>kV|(?i:kilovolts?))(?![\w])")],
        "count": [re.compile(rf"(?<![\w.,])(?P<num>{NUM}){scale_re}\s+(?P<adj>(?:[a-z][a-z-]*\s+){{0,{gap}}}?)(?P<noun>(?i:{noun_alt}))(?![A-Za-z])")] if nouns else [],
        "number": [re.compile(rf"(?<![\w.,])(?P<num>{NUM}){scale_re}(?![\w])")],
    }
    labels = nc.get("label_words", [])
    label_re = re.compile(rf"(?i:\b(?:{_alt(labels)})\.?\s*)$") if labels else None
    return {"rx": rx, "scales": scales, "cur": cur_alias, "minor": minor, "nouns": [n.lower() for n in nouns], "label_re": label_re}


def _scale(m: re.Match, c: dict) -> tuple[float, str | None]:
    s = m.groupdict().get("scale")
    if not s:
        return 1.0, None
    s = s.lower()
    return (1e6 if s == "m" else c["scales"][s]), s


def _singular(noun: str, nouns: list[str]) -> str:
    n = re.sub(r"\s+", " ", noun.lower())
    for cand in (n, n[:-3] + "y" if n.endswith("ies") else n, n[:-2] if n.endswith("es") else n, n[:-1] if n.endswith("s") else n):
        if cand in nouns:
            return cand
    return n


def _span(kind: str, m: re.Match, value: float, scale: float, unit: str, norm_value: float, norm_unit: str) -> dict:
    label = "PERCENT" if kind == "percent" else ("NUMBER" if kind == "number" else "QUANTITY")
    return {"label": label, "kind": kind, "start": m.start(), "end": m.end(), "text": m.group(0).strip(),
            "value": value, "scale": scale, "unit": unit, "norm_value": round(norm_value, 9), "norm_unit": norm_unit,
            "norm": f"{_num(round(norm_value, 9))}{norm_unit}" if norm_unit in ("%", "") else f"{_num(round(norm_value, 9))} {norm_unit}"}


def _candidates(text: str, c: dict) -> list[dict]:
    out = []
    for kind, rxs in c["rx"].items():
        for rx in rxs:
            for m in rx.finditer(text):
                v = to_float(m.group("num"))
                if kind in ("price", "currency"):
                    if m.start("cur") > m.start("num") and not m.group("scale") and _YEAR.fullmatch(m.group("num")):
                        continue        # "2022 USD", "2023$/MWh": a price base year, not an amount
                    cur = m.group("cur").lower()
                    code, mult = (c["minor"][cur] if cur in c["minor"] else (c["cur"].get(cur), 1.0))
                    if code is None:
                        continue
                    sc, _ = _scale(m, c)
                    if kind == "price":
                        f, base = _DENOM[m.group("den").lower()]
                        out.append(_span("price", m, v, sc, f"{code}/{m.group('den')}", v * sc * mult * f, f"{code}/{base}"))
                    else:
                        out.append(_span("currency", m, v, sc, code, v * sc * mult, code))
                elif kind == "powerenergy":
                    raw = m.group("unit")
                    u = raw if raw in UNIT_BASE else _WORD_UNIT[re.sub(r"s$", "", re.sub(r"[\s-]+", "-", raw.lower()))]
                    f, base, k = UNIT_BASE[u]
                    out.append(_span(k, m, v, 1.0, u, v * f, base))
                elif kind == "percent":
                    out.append(_span("percent", m, v, 1.0, "%", v, "%"))
                elif kind == "pp":
                    out.append(_span("pp", m, v, 1.0, "pp", v, "pp"))
                elif kind in ("length", "area"):
                    table = _LENGTH if kind == "length" else _AREA
                    raw = re.sub(r"\s+", " ", m.group("unit")).replace("sq. km", "sq km").replace("sq.km", "sq km")
                    key = raw if raw in table else raw.lower()
                    key = key if key in table else re.sub(r"s$", "", key)
                    if key not in table:
                        continue
                    out.append(_span(kind, m, v, 1.0, key, v * table[key], "m" if kind == "length" else "km2"))
                elif kind == "voltage":
                    out.append(_span("voltage", m, v, 1.0, "kV", v, "kV"))
                elif kind == "count":
                    if not m.group("scale") and _YEAR.fullmatch(m.group("num")):
                        continue
                    sc, _ = _scale(m, c)
                    noun = _singular(m.group("noun"), c["nouns"])
                    out.append(_span("count", m, v, sc, noun, v * sc, noun))
                else:   # bare number
                    if not m.group("scale") and _YEAR.fullmatch(m.group("num")):
                        continue
                    if c["label_re"] is not None and c["label_re"].search(text[max(0, m.start() - 20):m.start()]):
                        continue
                    sc, _ = _scale(m, c)
                    out.append(_span("number", m, v, sc, "", v * sc, ""))
    return out


def resolve(cands: list[dict]) -> list[dict]:
    """Non-overlapping spans: longest first, then kind priority, then leftmost."""
    cands = sorted(cands, key=lambda e: (-(e["end"] - e["start"]), PRIORITY.get(e["kind"], 8), e["start"]))
    kept: list[dict] = []
    for e in cands:
        if all(e["end"] <= k["start"] or e["start"] >= k["end"] for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: e["start"])


def parse(text: str, cfg: dict, kinds: set[str] | None = None) -> list[dict]:
    """All number spans of `text` (see module doc). `kinds` keeps only those kinds after overlap resolution."""
    out = resolve(_candidates(text, _compiled(_key(cfg))))
    return [e for e in out if kinds is None or e["kind"] in kinds]


def config_hash(cfg: dict) -> str:
    import hashlib
    return hashlib.sha256(_key(cfg).encode()).hexdigest()[:12]
