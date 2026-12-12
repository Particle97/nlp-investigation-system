"""Text cleaning shared by all parsers. Pure functions."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t   ]+")
_PAGE_NUM = re.compile(r"^\s*(page\s+)?\d{1,4}(\s*(/|of)\s*\d{1,4})?\s*$", re.I)


def clean_text(text: str) -> str:
    """Normalise unicode/whitespace, re-join hyphenated line breaks, keep paragraph breaks (blank lines)."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL.sub("", text).replace("­", "").replace("�", "")  # soft hyphen, unmapped-glyph marker
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = text.replace("\uf02d", "-")  # U+F02D: Symbol-font dash used as a list bullet in some PDFs (P14); after the rejoin above
    text = _SPACES.sub(" ", text)
    paras = []
    for block in re.split(r"\n\s*\n", text):
        line = " ".join(ln.strip() for ln in block.split("\n") if ln.strip())
        if line:
            paras.append(line)
    return "\n\n".join(paras)


def split_paragraphs(text: str) -> list[str]:
    return [p for p in clean_text(text).split("\n\n") if p]


def strip_repeated_lines(pages: list[str], min_pages: int = 4, frac: float = 0.5) -> list[str]:
    """Drop running headers/footers: lines (digits masked) that start or end >= frac of pages. Also bare page numbers."""
    if len(pages) < min_pages:
        return [_drop_page_numbers(p) for p in pages]
    mask = lambda s: re.sub(r"\d+", "#", s.strip().lower())
    counts: Counter = Counter()
    for p in pages:
        lines = [ln for ln in p.split("\n") if ln.strip()]
        edge = {mask(ln) for ln in lines[:2] + lines[-2:]}
        counts.update(edge)
    repeated = {k for k, v in counts.items() if v >= frac * len(pages) and k}
    out = []
    for p in pages:
        lines = [ln for ln in p.split("\n") if ln.strip()]
        n = len(lines)
        keep = [ln for i, ln in enumerate(lines)
                if not ((i < 2 or i >= n - 2) and mask(ln) in repeated)]
        out.append(_drop_page_numbers("\n".join(keep)))
    return out


def _drop_page_numbers(page: str) -> str:
    return "\n".join(ln for ln in page.split("\n") if not _PAGE_NUM.match(ln))
