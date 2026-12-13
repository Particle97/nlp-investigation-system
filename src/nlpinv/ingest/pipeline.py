"""Parsed document -> list[Chunk] (+ per-chunk structured meta kept beside the chunk in the store)."""
from __future__ import annotations

from collections import Counter
from itertools import groupby

from ..schema import Chunk
from .chunking import Counter_, chunk_paragraphs, chunk_rows
from .dates import extract_period
from .parsers import Parsed


def make_chunks(p: Parsed, size: int, overlap: int, count: Counter_,
                period_rules: dict | None = None) -> list[tuple[Chunk, dict]]:
    """Returns [(Chunk, meta)]. chunk_id = f"{doc_id}#{i}" with i running over the whole document.
    period_rules: config `dates.period` (range / target-year exclusion for periods read from chunk text); a table's time
    column is used as is."""
    doc_id = p.doc.doc_id
    raw: list[tuple[str, str, str | None, dict]] = []  # text, section, period, meta
    # HTML: one section per h1-h3 heading, chunked separately so no chunk crosses a heading. Others: one stream.
    runs = [list(g) for _, g in groupby(p.paras, key=lambda x: x[1])] if p.doc.fmt == "html" else [p.paras]
    for run in runs:
        for text, label in (chunk_paragraphs(run, size, overlap, count) if run else []):
            raw.append((text, label, extract_period(text, period_rules), {}))
    for g in p.groups:
        for text, a, b in chunk_rows(g.rows, size, count):
            periods = [x for x in g.periods[a:b + 1] if x]
            period = Counter(periods).most_common(1)[0][0] if periods else extract_period(text, period_rules) \
                if g.times is None else None
            section = g.label
            if g.times:
                span = f"{g.times[a]}..{g.times[b]}" if g.times[a] != g.times[b] else g.times[a]
                section = f"{g.label} [{span}]".strip()
            raw.append((text, section, period, {"row_start": a, "row_end": b, "group": g.label}))
    return [(Chunk(chunk_id=f"{doc_id}#{i}", doc_id=doc_id, text=t, section=s, period=per), m)
            for i, (t, s, per, m) in enumerate(raw)]
