"""Exact and near-duplicate detection across documents.

* Exact copy: identical normalised text (or file sha256)  ->  `Document.duplicate_of = <canonical doc_id>`.
  Canonical = lowest doc_id, so P16 -> P01. Nothing is deleted; T05 retrieval is expected to skip docs with duplicate_of.
* Excerpt / near-duplicate: doc A is (almost) contained in doc B (an excerpt; or, if each contains the other, an edited copy:
  the later doc_id is flagged)
  ->  `meta["near_duplicate_of"] = B`, `meta["near_duplicate_containment"] = |A∩B|/|A|`. These docs are NOT filtered,
  because eval gold evidence cites excerpts (P15, P17, P18, H06, H07).

Why containment and not Jaccard: an executive summary that is 92% inside its full report has Jaccard only ~0.1 (the report
is 8x bigger), so a Jaccard cut-off near 0.5 finds nothing. Measured on this corpus (5-word shingles): P17 in P01 0.94,
P15 in P02 0.92, but successive yearly editions only 0.2-0.4, which must stay un-flagged.

Pipeline: per-doc MinHash signature + sorted hashed-shingle set (cached in <index>/enrich/dedup_<doc_id>.npz, keyed by the
doc's text hash) -> datasketch MinHashLSH at a low Jaccard threshold generates candidate pairs -> exact containment on the
cached shingle sets decides. Recomputed from the cache on every build, so removing a canonical doc un-flags its copies.
CSV/JSON row dumps are skipped (they share boilerplate): they only get the exact-copy check.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
SCHEME = "affine32"  # datasketch>=2 MinHash scheme; part of the cache key so an upgrade cannot reuse stale signatures


def doc_text_hash(chunks: list[dict]) -> str:
    return hashlib.sha256("\n".join(" ".join(c["text"].split()).lower() for c in chunks).encode()).hexdigest()


def shingle_hashes(chunk_texts: list[str], n: int) -> np.ndarray:
    """Sorted unique uint64 hashes of word n-grams (shingled per chunk so no n-gram spans a chunk boundary)."""
    out: set[int] = set()
    for t in chunk_texts:
        w = _TOKEN.findall(t.lower())
        for i in range(len(w) - n + 1):
            out.add(int.from_bytes(hashlib.blake2b(" ".join(w[i:i + n]).encode(), digest_size=8).digest(), "little"))
    return np.array(sorted(out), dtype=np.uint64)


def minhash_of(hashes: np.ndarray, num_perm: int):
    from datasketch import MinHash
    m = MinHash(num_perm=num_perm, scheme=SCHEME)
    if len(hashes):
        m.update_batch([h.tobytes() for h in hashes])
    return m


def containment(a: np.ndarray, b: np.ndarray) -> float:
    """|A∩B| / |A| for sorted unique hash arrays."""
    return float(len(np.intersect1d(a, b, assume_unique=True)) / len(a)) if len(a) else 0.0


def _signature(entry: dict, cfg_d: dict, cache_dir: Path | None) -> tuple[np.ndarray, np.ndarray]:
    """(shingle hashes, minhash hashvalues), loaded from / saved to the cache keyed by text hash + parameters."""
    th = doc_text_hash(entry["chunks"])
    key = hashlib.sha256(f"{th}|{cfg_d['shingle_words']}|{cfg_d['num_perm']}|{SCHEME}".encode()).hexdigest()[:16]
    f = cache_dir / f"dedup_{entry['doc']['doc_id']}.npz" if cache_dir else None
    if f is not None and f.exists():
        z = np.load(f)
        if str(z["key"]) == key:
            return z["shingles"], z["sig"]
    sh = shingle_hashes([c["text"] for c in entry["chunks"]], cfg_d["shingle_words"])
    sig = minhash_of(sh, cfg_d["num_perm"]).hashvalues.astype(np.uint64)
    if f is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(f, key=key, shingles=sh, sig=sig)
    return sh, sig


def find_duplicates(entries: dict[str, dict], cfg_d: dict, cache_dir: Path | None = None) -> dict:
    """entries: store.entries. Returns {"duplicate_of": {doc_id: canonical}, "near": {doc_id: (bigger_doc_id, containment)}}."""
    docs = {e["doc"]["doc_id"]: e for e in entries.values()}
    # 1) exact copies: same normalised text or same file sha256
    by_text: dict[str, list[str]] = {}
    for d, e in docs.items():
        by_text.setdefault(doc_text_hash(e["chunks"]), []).append(d)
        by_text.setdefault("sha:" + e["doc"]["sha256"], []).append(d)
    root = {d: d for d in docs}

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    for group in by_text.values():  # union-find; the lowest doc_id is always the root
        for d in group[1:]:
            ra, rb = find(group[0]), find(d)
            if ra != rb:
                root[max(ra, rb)] = min(ra, rb)
    dup = {d: find(d) for d in docs if find(d) != d}
    # 2) near-duplicates among canonical, shingle-able docs
    from datasketch import MinHash, MinHashLSH
    cand = sorted(d for d, e in docs.items() if d not in dup and e["doc"]["fmt"] in cfg_d["fmts"])
    sigs, shs = {}, {}
    for d in cand:
        shs[d], sigs[d] = _signature(docs[d], cfg_d, cache_dir)
    lsh = MinHashLSH(threshold=cfg_d["lsh_jaccard"], num_perm=cfg_d["num_perm"])
    mh = {}
    for d in cand:
        m = MinHash(num_perm=cfg_d["num_perm"], hashvalues=sigs[d].astype(np.uint64), scheme=SCHEME)
        mh[d] = m
        if len(shs[d]) >= cfg_d["min_shingles"]:
            lsh.insert(d, m)
    near: dict[str, tuple[str, float]] = {}
    seen: set[tuple[str, str]] = set()
    thr = cfg_d["containment"]
    for a in cand:
        for b in lsh.query(mh[a]):
            if b == a or (min(a, b), max(a, b)) in seen:
                continue
            seen.add((min(a, b), max(a, b)))
            inter = len(np.intersect1d(shs[a], shs[b], assume_unique=True))
            ca, cb = inter / len(shs[a]), inter / len(shs[b])  # share of each doc that lies inside the other
            if ca >= thr and cb >= thr:  # same-size edited copy: flag the later id, whichever has a few more shingles
                flagged, other, c = (a, b, ca) if a > b else (b, a, cb)
            elif ca >= thr:  # a is an excerpt of b
                flagged, other, c = a, b, ca
            elif cb >= thr:
                flagged, other, c = b, a, cb
            else:
                continue
            if len(shs[flagged]) >= cfg_d["min_shingles"] and (flagged not in near or c > near[flagged][1]):
                near[flagged] = (other, round(c, 4))
    return {"duplicate_of": dup, "near": near}


def apply_to_store(store, cfg_d: dict, cache_dir: Path | None = None) -> bool:
    """Recompute and write duplicate_of / meta['near_duplicate_of'] on every doc record. Returns True if anything changed."""
    res = find_duplicates(store.entries, cfg_d, cache_dir)
    changed = False
    for e in store.entries.values():
        doc = e["doc"]
        d = doc["doc_id"]
        want_dup = res["duplicate_of"].get(d)
        near = res["near"].get(d)
        meta = doc.setdefault("meta", {})
        if doc.get("duplicate_of") != want_dup:
            doc["duplicate_of"] = want_dup
            changed = True
        have = (meta.get("near_duplicate_of"), meta.get("near_duplicate_containment"))
        want = (near[0], near[1]) if near else (None, None)
        if have != want:
            meta.pop("near_duplicate_of", None)
            meta.pop("near_duplicate_containment", None)
            if near:
                meta["near_duplicate_of"], meta["near_duplicate_containment"] = near
            changed = True
    return changed
