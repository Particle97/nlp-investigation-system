"""Map eval evidence ("DOC :: verbatim quote") to the chunk ids that hold it (gold chunks for retrieval metrics).

Normalisation is the one of scripts/validate_eval.py (NFKC, soft hyphens, line-break hyphens dropped OR kept, curly quotes
and dashes, whitespace, casefold); tests/test_gold.py checks the two stay identical. Chunk text additionally has its table
cell separators (' | ', written by the T03 table rendering) turned into spaces before normalising.

For each evidence item:
  in_doc     chunks of the cited doc whose normalised text contains the quote
  span       if none: a pair of adjacent chunks of the cited doc (DOC#i, DOC#i+1) whose merged text contains it (the quote
             crosses a chunk boundary; the chunker's overlap is removed before matching). Both chunks count as gold.
  elsewhere  chunks of OTHER active docs whose text contains the same quote (excerpts / reprints, e.g. P17 inside P01):
             the same text is the same evidence, so metrics accept them too.
  An item matching nothing is reported in `unmatched`, never skipped silently.
Only active chunks are searched (docs with duplicate_of are not indexed, so they can never be retrieved).
Items of the "DOC#n" form are taken as given.
"""
from __future__ import annotations

import re
import unicodedata

QUOTE_RE = re.compile(r"^(?P<doc>[A-Za-z]\d+)\s*::\s*(?P<quote>.+)$", re.S)
CHUNK_RE = re.compile(r"^(?P<doc>[A-Za-z]\d+)#(?P<chunk>\d+)$")
_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                        "–": "-", "—": "-", "−": "-"})


def norm(s: str, keep_hyphen: bool = False) -> str:
    """Identical to scripts/validate_eval.py::norm."""
    s = unicodedata.normalize("NFKC", s).replace("­", "")
    s = re.sub(r"(\w)-\s*\n\s*(\w)", (r"\1-\2" if keep_hyphen else r"\1\2"), s)
    s = s.translate(_TRANS)
    return re.sub(r"\s+", " ", s).strip().casefold()


_CELL = re.compile(r"[ \t]*\|[ \t]*")


def _forms(text: str) -> tuple[str, str]:
    text = _CELL.sub(" ", text)   # T03 writes HTML/CSV table cells as 'a | b'; the raw text the quotes come from has no pipes
    return norm(text), norm(text, keep_hyphen=True)


def merge_adjacent(a: str, b: str, min_overlap: int = 20) -> str:
    """a + b without the overlap the chunker repeats at the start of b (normalised strings). If no overlap is found the two
    are joined with a space (chunks split at a paragraph or section boundary)."""
    probe = b[:min_overlap]
    if len(probe) == min_overlap:
        p = a.rfind(probe)
        while p != -1:
            if b.startswith(a[p:]):
                return a[:p] + b
            p = a.rfind(probe, 0, p)
    return a + " " + b


def _chunk_no(cid: str) -> int:
    return int(cid.rsplit("#", 1)[1])


class GoldMapper:
    def __init__(self, chunk_ids: list[str], texts: list[str], doc_ids: list[str]):
        self.chunk_ids = list(chunk_ids)
        self.forms = [_forms(t) for t in texts]
        self.by_doc: dict[str, list[int]] = {}
        for i, d in enumerate(doc_ids):
            self.by_doc.setdefault(d, []).append(i)
        for d in self.by_doc:
            self.by_doc[d].sort(key=lambda i: _chunk_no(self.chunk_ids[i]))
        self.doc_of = list(doc_ids)

    @classmethod
    def from_corpus(cls, corpus) -> "GoldMapper":
        return cls(corpus.chunk_ids, corpus.texts, list(corpus.doc_ids))

    def _contains(self, i: int, q: str) -> bool:
        return any(q in f for f in self.forms[i])

    def map_item(self, item: str) -> dict:
        item = item.strip()
        m = CHUNK_RE.match(item)
        if m:
            ok = item in set(self.chunk_ids)
            return {"item": item, "doc": m.group("doc"), "in_doc": [item] if ok else [], "span": [], "elsewhere": [],
                    "gold": [item] if ok else []}
        m = QUOTE_RE.match(item)
        if not m:
            raise ValueError(f"bad evidence format: {item[:60]!r}")
        doc, q = m.group("doc"), norm(m.group("quote"))
        rows = self.by_doc.get(doc, [])
        in_doc = [self.chunk_ids[i] for i in rows if self._contains(i, q)]
        span: list[str] = []
        if not in_doc:
            for i, j in zip(rows, rows[1:]):
                if _chunk_no(self.chunk_ids[j]) != _chunk_no(self.chunk_ids[i]) + 1:
                    continue
                if any(q in merge_adjacent(a, b) for a, b in zip(self.forms[i], self.forms[j])):
                    span = [self.chunk_ids[i], self.chunk_ids[j]]
                    break
        elsewhere = [self.chunk_ids[i] for i in range(len(self.chunk_ids))
                     if self.doc_of[i] != doc and self._contains(i, q)]
        return {"item": item, "doc": doc, "in_doc": in_doc, "span": span, "elsewhere": elsewhere,
                "gold": in_doc + span + elsewhere}

    def map_query(self, row: dict) -> dict:
        items = [self.map_item(e) for e in row.get("evidence") or []]
        return {"id": row["id"], "type": row["type"], "items": items,
                "gold_docs": sorted({it["doc"] for it in items}),
                "unmatched": [it["item"] for it in items if not it["gold"]]}
