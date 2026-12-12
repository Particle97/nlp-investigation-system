"""Shared data contract between modules. Change with care: every ticket depends on it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Document:
    doc_id: str
    source_path: str
    fmt: Literal["pdf", "html", "csv", "txt", "json"]
    title: str = ""
    date: str | None = None          # ISO date if known (publication / reporting period)
    doc_type: str | None = None      # set by classifier (T04)
    duplicate_of: str | None = None  # set by dedup (T04)
    meta: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str                    # f"{doc_id}#{i}"
    doc_id: str
    text: str
    section: str = ""
    period: str | None = None        # reporting period mentioned in the chunk, e.g. "2023"
    # Entities: [{"text","label"}] plus optional keys added by enrich.ner: start/end (char offsets), norm (canonical key for
    # joins), score, and for QUANTITY/PERCENT: value, unit, norm_value, norm_unit, kind. Not stored for CSV chunks: use
    # enrich.ner.entities_of(). Relations: [{"head","rel","tail"}] plus head_label, tail_label, sent_start/sent_end, via.
    entities: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)


@dataclass
class Hit:
    chunk_id: str
    score: float
    retriever: str                   # "bm25" | "dense" | "graph" | "fused" ...


@dataclass
class Claim:
    text: str
    sources: list[str]               # chunk_ids
    status: Literal["supported", "conflicting", "inferred", "unsupported"] = "unsupported"
    confidence: float = 0.0


@dataclass
class Answer:
    question: str
    supported_facts: list[Claim] = field(default_factory=list)
    conflicting_evidence: list[dict] = field(default_factory=list)  # {"claims":[Claim,Claim],"kind":"genuine|period|entity|scope|terminology"}
    inferences: list[Claim] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    uncertainty: str = ""
    abstained: bool = False
    trace: dict = field(default_factory=dict)  # sub-queries, retrievers used, timings
