"""Token counting and chunking.

Prose is chunked paragraph-aware with a token overlap; tabular rows are packed whole (no overlap, never split
mid-row unless a single row exceeds the budget). `reserve` keeps room for [CLS]/[SEP] so chunks fit MiniLM's 256 limit.
"""
from __future__ import annotations

import logging
import math
import re
from functools import lru_cache
from typing import Callable

log = logging.getLogger(__name__)
Counter_ = Callable[[str], int]
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
WORD_TOKEN_RATIO = 1.3  # conservative words->wordpieces factor used when no tokenizer is available


@lru_cache(maxsize=4)
def get_counter(model_name: str | None = None) -> Counter_:
    """Token counter for `model_name`. Tries a locally cached HF tokenizer (never touches the network);
    on any failure falls back to a conservative word-based estimate, with one warning."""
    if model_name:
        try:
            from transformers import AutoTokenizer  # heavy import, only when needed
            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            return lambda s: len(tok.encode(s, add_special_tokens=False))
        except Exception as e:  # ImportError, OSError (not cached), anything else
            log.warning("tokenizer %r unavailable (%s: %s); using word-based estimate (x%.1f)",
                        model_name, type(e).__name__, str(e)[:80], WORD_TOKEN_RATIO)
    return approx_count


def approx_count(s: str) -> int:
    return math.ceil(len(s.split()) * WORD_TOKEN_RATIO)


def _split_words(text: str, budget: int, count: Counter_) -> list[str]:
    """Last resort: greedy word windows within budget."""
    out, cur = [], []
    for w in text.split():
        if cur and count(" ".join(cur + [w])) > budget:
            out.append(" ".join(cur))
            cur = []
        cur.append(w)
    if cur:
        out.append(" ".join(cur))
    return out


def _units(text: str, budget: int, count: Counter_) -> list[str]:
    """A paragraph, or its sentences / word windows if it alone exceeds the budget."""
    if count(text) <= budget:
        return [text]
    out = []
    for s in _SENT.split(text):
        out.extend([s] if count(s) <= budget else _split_words(s, budget, count))
    return out


def _tail(text: str, overlap: int, count: Counter_) -> str:
    words = text.split()
    tail: list[str] = []
    for w in reversed(words):
        if count(" ".join([w] + tail)) > overlap:
            break
        tail.insert(0, w)
    return " ".join(tail)


def chunk_paragraphs(paras: list[tuple[str, str]], size: int, overlap: int, count: Counter_,
                     reserve: int = 2) -> list[tuple[str, str]]:
    """paras: [(text, label)] -> [(chunk_text, label_of_first_paragraph)].
    Packs whole paragraphs up to size-reserve tokens; the next chunk starts with the last `overlap` tokens."""
    budget = size - reserve
    if budget <= 0 or overlap >= budget:
        raise ValueError("need size - reserve > overlap > = 0")
    chunks: list[tuple[str, str]] = []
    cur: list[str] = []
    cur_label = ""
    carried = False  # current buffer holds only an overlap tail

    def flush():
        nonlocal cur, carried
        text = "\n\n".join(cur)
        chunks.append((text, cur_label))
        tail = _tail(text, overlap, count) if overlap else ""
        cur, carried = ([tail] if tail else []), bool(tail)

    for text, label in paras:
        for u in _units(text, budget - overlap, count):  # leave room so tail + unit always fits
            if cur and not carried and count("\n\n".join(cur + [u])) > budget:
                flush()
            if not cur or carried:
                cur_label = label  # label of the first real (non-overlap) unit
            cur.append(u)
            carried = False
    if cur and not carried:
        chunks.append(("\n\n".join(cur), cur_label))
    return chunks


def chunk_rows(rows: list[str], size: int, count: Counter_, reserve: int = 2) -> list[tuple[str, int, int]]:
    """rows -> [(text, first_row_idx, last_row_idx)] packed greedily at row boundaries, one row per line.
    A single over-budget row is split at '; ' (column) boundaries, then words."""
    budget = size - reserve
    out: list[tuple[str, int, int]] = []
    cur: list[str] = []
    start = 0

    def close(end: int):
        nonlocal cur
        if cur:
            out.append(("\n".join(cur), start, end))
            cur = []

    for i, row in enumerate(rows):
        if count(row) > budget:
            close(i - 1)
            parts, buf = [], []
            for col in row.split("; "):
                if buf and count("; ".join(buf + [col])) > budget:
                    parts.append("; ".join(buf))
                    buf = []
                buf.append(col)
            parts.append("; ".join(buf))
            for p in parts:
                out.extend((q, i, i) for q in ([p] if count(p) <= budget else _split_words(p, budget, count)))
            start = i + 1
            continue
        if cur and count("\n".join(cur + [row])) > budget:
            close(i - 1)
        if not cur:
            start = i
        cur.append(row)
    close(len(rows) - 1)
    return out
