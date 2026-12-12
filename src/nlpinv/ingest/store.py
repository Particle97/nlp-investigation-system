"""Incremental JSONL store. One `doc` line per source file (with its sha256 + params fingerprint), followed by its
`chunk` lines. Rewritten atomically; unchanged files' records are carried over untouched."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from ..schema import Chunk, Document


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def params_fingerprint(**params) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        # filename -> {"doc": dict, "chunks": [dict]}
        self.entries: dict[str, dict] = {}
        if self.path.exists():
            self._load()

    def _load(self):
        cur = None
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["type"] == "doc":
                    cur = self.entries.setdefault(rec["file"], {"doc": rec, "chunks": []})
                elif rec["type"] == "chunk" and cur is not None:
                    cur["chunks"].append(rec)

    def is_current(self, filename: str, sha: str, params: str) -> bool:
        e = self.entries.get(filename)
        return bool(e) and e["doc"]["sha256"] == sha and e["doc"]["params"] == params

    def put(self, filename: str, sha: str, params: str, doc: Document, chunks: list[tuple[Chunk, dict]]):
        self.entries[filename] = {
            "doc": {"type": "doc", "file": filename, "sha256": sha, "params": params, **asdict(doc)},
            "chunks": [{"type": "chunk", **asdict(c), "meta": m} for c, m in chunks],
        }

    def remove(self, filename: str):
        self.entries.pop(filename, None)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for name in sorted(self.entries):
                e = self.entries[name]
                f.write(json.dumps(e["doc"], ensure_ascii=False) + "\n")
                for c in e["chunks"]:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)

    # read helpers
    def documents(self) -> list[Document]:
        # keep only Document's own fields: record bookkeeping (type/file/sha256/params) and any key a later stage adds
        # to the doc line are ignored instead of raising TypeError
        keys = Document.__dataclass_fields__.keys()
        return [Document(**{k: e["doc"][k] for k in keys if k in e["doc"]}) for e in self.entries.values()]

    def chunks(self) -> list[Chunk]:
        keys = Chunk.__dataclass_fields__.keys()
        return [Chunk(**{k: c[k] for k in keys}) for e in self.entries.values() for c in e["chunks"]]
