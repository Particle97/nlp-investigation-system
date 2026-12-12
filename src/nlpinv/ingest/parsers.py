"""Format parsers. `parse(path, doc_id, pub_date)` -> Parsed (a Document plus prose paragraphs and/or table groups).

Prose formats (pdf, html, txt, json objects) yield `paras`: [(text, section_label)].
Tabular formats (csv, json record lists) yield `groups`: rows rendered as "col: value; col: value" sentences.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..schema import Document
from .clean import clean_text, split_paragraphs, strip_repeated_lines
from .dates import doc_date, extract_period, normalise_date

log = logging.getLogger(__name__)
SUPPORTED = {".pdf": "pdf", ".html": "html", ".htm": "html", ".csv": "csv", ".json": "json", ".txt": "txt"}
MIN_CHARS_PER_PAGE = 50  # below this average a PDF is flagged as (near-)empty, e.g. scanned images


@dataclass
class Group:
    label: str
    rows: list[str]
    periods: list[str | None]
    times: list[str] | None = None   # raw value of the time column per row, for section labels


@dataclass
class Parsed:
    doc: Document
    paras: list[tuple[str, str]] = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse(path: str | Path, doc_id: str | None = None, pub_date: str | None = None) -> Parsed:
    path = Path(path)
    fmt = SUPPORTED.get(path.suffix.lower())
    if fmt is None:
        raise ValueError(f"unsupported file type: {path.suffix}")
    doc_id = doc_id or path.stem.split("_")[0]
    fn = {"pdf": _pdf, "html": _html, "csv": _csv, "json": _json, "txt": _txt}[fmt]
    p = fn(path, Document(doc_id=doc_id, source_path=str(path).replace("\\", "/"), fmt=fmt))
    text_for_date = " ".join(t for t, _ in p.paras[:5]) or p.doc.title
    p.doc.date = doc_date(pub_date, text_for_date) if (pub_date or p.paras) else normalise_date(pub_date)
    return p


# ---------- prose ----------
def _pdf(path: Path, doc: Document) -> Parsed:
    from pypdf import PdfReader
    out = Parsed(doc)
    reader = PdfReader(str(path))
    raw = []
    for i, page in enumerate(reader.pages, 1):
        try:
            raw.append(page.extract_text() or "")
        except Exception as e:  # corrupt page: keep going
            raw.append("")
            out.warnings.append(f"page {i}: extraction failed ({type(e).__name__})")
    pages = strip_repeated_lines(raw)
    chars = sum(len(p.strip()) for p in pages)
    doc.meta["n_pages"] = len(pages)
    if not pages or chars / len(pages) < MIN_CHARS_PER_PAGE:
        out.warnings.append(f"empty or near-empty text ({chars} chars over {len(pages)} pages); scanned PDF?")
    for i, pg in enumerate(pages, 1):
        out.paras += [(t, f"p. {i}") for t in split_paragraphs(pg)]
    meta_title = (getattr(reader.metadata, "title", None) or "").strip() if reader.metadata else ""
    first = out.paras[0][0][:120] if out.paras else ""
    doc.title = meta_title or first or path.stem
    return out


_BOILER_TAGS = ["script", "style", "noscript", "nav", "footer", "aside", "form", "svg", "iframe",
                "button", "select", "template"]  # <header> is handled separately: only site-wide headers are dropped
_BOILER_ATTR = re.compile(r"cookie|consent|banner|breadcrumb|sidebar|share|social|newsletter|menu|skip-link|"
                          r"site-header|site-footer|pagination|related|subscribe|modal|"
                          r"sub-?nav|left-?nav|top-?nav|dropdown|\balert\b", re.I)  # NOT bare "navigation": EC wraps content in inpage-navigation-container
_BLOCKS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "pre", "blockquote", "dt", "dd", "figcaption"]
_CONTAINERS = ["div", "section"]  # their own loose text (not wrapped in a block tag) is collected too
_INLINE = {"a", "abbr", "b", "bdi", "br", "cite", "code", "data", "dfn", "em", "i", "kbd", "mark", "q", "s", "samp",
           "small", "span", "strong", "sub", "sup", "time", "u", "var", "wbr"}
MIN_LOOSE_CHARS = 40  # loose div/section text shorter than this is usually a label, counter or widget text
MIN_LOOSE_CHARS_IN_HEADER = 1  # inside an article <header> short loose text is metadata (date line, byline), so keep it


def _loose_runs(el) -> list[str]:
    """Text directly inside a div/section: runs of strings and inline tags, split wherever a block-level child sits.
    Text inside block children is not included (those children are collected on their own). A run made only of link
    text (a bare link, a "related links" entry) is navigation, not prose, and is skipped."""
    from bs4 import Comment, NavigableString, Tag
    runs, cur, prose = [], [], False

    def flush():
        if prose:
            runs.append(" ".join(" ".join(cur).split()))

    for ch in el.children:
        if isinstance(ch, Comment):
            continue
        if isinstance(ch, NavigableString):
            cur.append(str(ch))
            prose |= bool(ch.strip())
        elif isinstance(ch, Tag) and ch.name in _INLINE and ch.find(_BLOCKS + _CONTAINERS) is None:
            text = " " if ch.name == "br" else ch.get_text(" ")
            cur.append(text)
            prose |= ch.name != "a" and any(t.strip() and t.find_parent("a") is None
                                            for t in ch.find_all(string=True) if not isinstance(t, Comment))
        else:  # a block-level child ends the current run
            flush()
            cur, prose = [], False
    flush()
    return [r for r in runs if r]


def _html(path: Path, doc: Document) -> Parsed:
    from bs4 import BeautifulSoup
    out = Parsed(doc)
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for t in soup(_BOILER_TAGS):
        t.decompose()
    for t in soup("header"):  # a site-wide header is boilerplate; one inside <main>/<article> is the article's own
        if t.parent is not None and t.find_parent(["main", "article"]) is None:
            t.decompose()
    doomed = [t for t in soup.find_all(True)
              if t.attrs is not None and _BOILER_ATTR.search(" ".join([str(t.get("id", "")), *t.get("class", [])]))
              and t.name not in ("html", "body", "main", "article")]
    for t in doomed:
        if t.parent is not None:
            t.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    label = ""
    for el in root.find_all(_BLOCKS + _CONTAINERS):
        if el.name in _CONTAINERS:
            if el.find_parent(_BLOCKS) is not None:
                continue  # inside an already-collected block
            in_header = el.find_parent("header") is not None
            min_chars = MIN_LOOSE_CHARS_IN_HEADER if in_header else MIN_LOOSE_CHARS
            for run in _loose_runs(el):
                text = clean_text(run).replace("\n\n", " ")
                if len(text) >= min_chars:
                    out.paras.append((text, label))
            continue
        if el.name in ("p", "li", "tr", "pre", "blockquote", "dt", "dd", "figcaption") and \
                el.find_parent(["li", "tr", "blockquote", "pre"]) is not None:
            continue  # already part of an enclosing block
        sep = " | " if el.name == "tr" else " "
        text = clean_text(el.get_text(sep, strip=True)).replace("\n\n", " ")
        if not text:
            continue
        if el.name in ("h1", "h2", "h3"):  # only h1-h3 open a new section (chunks never cross them)
            label = text[:120]
            if not title:
                title = text
        out.paras.append((text, label))
    doc.title = title or path.stem
    if not out.paras:
        out.warnings.append("no text extracted from HTML body")
    return out


def _txt(path: Path, doc: Document) -> Parsed:
    text = path.read_bytes().decode("utf-8", errors="replace")
    paras = split_paragraphs(text)
    doc.title = paras[0][:120] if paras else path.stem
    out = Parsed(doc, paras=[(t, "") for t in paras])
    if not paras:
        out.warnings.append("empty text file")
    return out


# ---------- tabular ----------
_TIME_NAMES = ("year", "date", "period", "quarter", "month")


def _table_to_groups(df: pd.DataFrame, doc: Document) -> list[Group]:
    df = df.dropna(how="all")
    cols = [str(c).strip() for c in df.columns]
    doc.meta.update(columns=cols, n_rows=int(len(df)))
    time_col = next((c for c in cols if c.lower() in _TIME_NAMES), None) or \
        next((c for c in cols if any(t in c.lower() for t in _TIME_NAMES)), None)
    doc.meta["time_column"] = time_col
    first = cols[0]
    key = None
    ser = df.iloc[:, 0].astype(str)
    if first != time_col and not ser.str.fullmatch(r"[\d.\-/: ]+").all() and ser.nunique() <= 0.5 * len(df):
        key = first  # categorical leading column (e.g. Area): one group per value, order preserved
    df.columns = cols
    groups: dict[str, Group] = {}
    for rec in df.to_dict("records"):
        parts = [f"{c}: {v}" for c, v in rec.items() if v is not None and str(v).strip() not in ("", "nan")]
        if not parts:
            continue
        gl = f"{key}={rec[key]}" if key else ""
        g = groups.setdefault(gl, Group(gl, [], [], [] if time_col else None))
        g.rows.append("; ".join(parts))
        tv = str(rec.get(time_col, "")) if time_col else ""
        g.periods.append(extract_period(tv) if time_col else None)
        if g.times is not None:
            g.times.append(tv)
    return list(groups.values())


def _csv(path: Path, doc: Document) -> Parsed:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding_errors="replace")
    out = Parsed(doc)
    doc.title = path.stem
    out.groups = _table_to_groups(df, doc)
    if not out.groups:
        out.warnings.append("CSV has no non-empty rows")
    return out


def _flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def _records(data):
    if isinstance(data, list) and data and all(isinstance(r, dict) for r in data):
        return data
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list) and v and all(isinstance(r, dict) for r in v)]
        if len(lists) == 1:
            return lists[0]
    return None


def _json(path: Path, doc: Document) -> Parsed:
    data = json.loads(path.read_bytes().decode("utf-8", errors="replace"))
    out = Parsed(doc)
    doc.title = (data.get("title") if isinstance(data, dict) and isinstance(data.get("title"), str) else path.stem)
    recs = _records(data)
    if recs is not None:
        df = pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()}
                           for r in recs]).astype(object).where(lambda d: d.notna(), None)
        out.groups = _table_to_groups(df.map(lambda v: None if v is None else str(v)), doc)
    else:
        out.paras = [(f"{k}: {v}", "") for k, v in _flatten(data) if v not in (None, "")]
    if not out.groups and not out.paras:
        out.warnings.append("JSON has no content")
    return out
