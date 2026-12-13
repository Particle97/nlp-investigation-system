"""T09 contradiction and evidence intelligence: are two figures a genuine conflict, or only a difference of kind?

Two atomic claims (reasoning.normalize: one number + subject + qualifiers + period, all read from the claim's own sentence)
are classified by rules, checked in this order, the first that applies wins:
  terminology  the values agree once written in base units and read at their written precision ("1,500 MW" = "1.5 GW",
               "almost 2 GW" ~ 1.9 GW). Not a conflict. (Only if neither period nor subject says they are different things.)
  period       both are dated and the dates differ (2022 vs 2023, 2023-2027 vs 2024-2030, "today" in a 2023 vs a 2024 report)
  entity       different subjects of the same level (Sweden vs France)
  scope        a region nested in a larger one (EU inside Europe), or a qualifier set that differs (onshore vs total, gross vs
               net, installed vs ordered, expected vs needed)
  genuine      none of the above explains why the numbers differ
Numbers decide. NLI (T07) is a second signal on the unit-normalised sentences (both directions, threshold
contradictions.nli.threshold, never tuned): it is the confidence of a genuine conflict, and a genuine finding it does not
confirm is reported as uncertain. Unknown subjects or periods never create a difference (no evidence of one).

  python -m nlpinv.reasoning.contradictions --chunks P05#24 P11#40                 every comparable claim pair of two chunks
  python -m nlpinv.reasoning.contradictions --chunks P05#24 P11#40 --values "1,386 MW" "1,386 GW"   one named pair
  python -m nlpinv.reasoning.contradictions --chunks C1 C2 C3 --question "..."    question-guided, any number of chunks
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter

from ..schema import Answer, Claim
from .normalize import AtomicClaim, canon_name, claims_in_chunk, same_period, synonym_map, to_chunk

KINDS = ("genuine", "period", "entity", "scope", "terminology")
_WS = re.compile(r"\s+")


# ---- rules (pure, no models) ---------------------------------------------------------------------
def intersects(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Open intervals: 1.9 GW (1.85-1.95) and 1.8 GW (1.75-1.85) only touch at a rounding edge, they do not agree."""
    eps = 1e-9 * max(1.0, *(abs(x) for x in (*a, *b) if not math.isinf(x)))
    return a[0] < b[1] - eps and b[0] < a[1] - eps


def _contains(regions: dict[str, set[str]], x: str, y: str, depth: int = 3) -> bool:
    members = regions.get(x, set())
    return y in members or (depth > 0 and any(_contains(regions, m, y, depth - 1) for m in members))


def region_map(cfg: dict) -> dict[str, set[str]]:
    syn = synonym_map(cfg["terminology"]["synonyms"])
    return {canon_name(k, syn): {canon_name(m, syn) for m in v} for k, v in cfg["contradictions"]["regions"].items()}


def entity_relation(a: AtomicClaim, b: AtomicClaim, regions: dict[str, set[str]]) -> str:
    """unknown | same | nested | different, from the subjects (nearest named entity) and the entities of their clauses."""
    if not a.subject or not b.subject:
        return "unknown"
    if a.subject == b.subject:
        return "same"
    if _contains(regions, a.subject, b.subject) or _contains(regions, b.subject, a.subject):
        return "nested"
    if set(a.mentions) & set(b.mentions):
        return "same"
    return "different"


def scope_differences(a: AtomicClaim, b: AtomicClaim, cfg: dict) -> list[str]:
    """Qualifier groups in which the two claims differ. Segment / accounting groups also differ when only one claim names a
    word ("onshore" vs nothing = a part vs the whole); the other groups differ only when both name different words."""
    one_sided = set(cfg["contradictions"]["scope_one_sided"])
    out = []
    for g in cfg["contradictions"]["scope_groups"]:
        sa, sb = set(a.qualifiers.get(g, [])), set(b.qualifiers.get(g, []))
        if sa == sb or (g not in one_sided and (not sa or not sb)):
            continue
        out.append(f"{g}: {', '.join(sorted(sa)) or '-'} vs {', '.join(sorted(sb)) or '-'}")
    return out


def _fmt_period(p: dict | None) -> str:
    return "undated" if not p else p["text"]


def slip_note(a: AtomicClaim, b: AtomicClaim, cfg: dict) -> str | None:
    """Same figure as written, base values a power of 1000 apart: a probable unit slip in one source."""
    na, nb = re.sub(r"[^\d.]", "", a.raw.split()[0] if a.raw.split() else ""), re.sub(r"[^\d.]", "", b.raw.split()[0] if b.raw.split() else "")
    if not na or na != nb or not a.value or not b.value:
        return None
    ratio = max(a.value, b.value) / min(a.value, b.value)
    if any(math.isclose(ratio, f, rel_tol=1e-9) for f in cfg["contradictions"]["numbers"]["slip_factors"]):
        return f"same figure written with units a factor {ratio:g} apart ({a.raw} vs {b.raw}): probably a unit slip in one source"
    return None


def classify(a: AtomicClaim, b: AtomicClaim, cfg: dict, regions: dict[str, set[str]] | None = None) -> dict:
    """{"kind": one of KINDS or None, "rule": ..., "reason": ..., "note": ...}. None = not a difference worth reporting
    (incomparable quantities, the same value written the same way, or equal values of different things)."""
    regions = region_map(cfg) if regions is None else regions
    if a.kind != b.kind or a.unit != b.unit:      # T10: same kind AND base unit (GBP vs USD, turbines vs projects)
        return {"kind": None, "rule": "incomparable", "reason": f"{a.kind} {a.unit} vs {b.kind} {b.unit}", "note": None}
    per, ent = same_period(a.period, b.period), entity_relation(a, b, regions)
    exact = math.isclose(a.value, b.value, rel_tol=1e-9, abs_tol=1e-9)
    close = exact or intersects(a.interval, b.interval)       # equal, or equal at the precision written
    if exact and _WS.sub("", a.raw.lower()) == _WS.sub("", b.raw.lower()):
        return {"kind": None, "rule": "agree", "reason": "same value, written the same way", "note": None}
    if exact and (per is False or ent == "different"):
        return {"kind": None, "rule": "coincidence", "reason": "equal values, but of different periods or subjects", "note": None}
    note = slip_note(a, b, cfg)
    lo, hi = sorted((abs(a.value), abs(b.value)))
    if note is None and lo > 0 and hi / lo > float(cfg["contradictions"]["numbers"]["genuine_max_ratio"]):
        return {"kind": None, "rule": "magnitude", "note": None,
                "reason": f"values differ by a factor {hi / lo:.0f}: not the same quantity"}
    if per is False:
        return {"kind": "period", "rule": "period", "note": None,
                "reason": f"periods differ: {_fmt_period(a.period)} vs {_fmt_period(b.period)}"}
    if ent == "different":
        return {"kind": "entity", "rule": "entity", "note": None, "reason": f"subjects differ: {a.subject} vs {b.subject}"}
    if ent == "nested":
        return {"kind": "scope", "rule": "scope", "note": None,
                "reason": f"one subject is nested in the other: {a.subject} / {b.subject}"}
    if close:
        return {"kind": "terminology", "rule": "terminology", "note": None,
                "reason": f"{a.raw} and {b.raw} are the same value at the precision written"}
    diff = scope_differences(a, b, cfg)
    if diff:
        return {"kind": "scope", "rule": "scope", "note": None, "reason": "qualifiers differ - " + "; ".join(diff)}
    return {"kind": "genuine", "rule": "residual", "note": note,
            "reason": "same subject, period and scope, but the values disagree beyond their written precision"}


# ---- NLI, pairing, Answer ------------------------------------------------------------------------
def _words_idf(claims: list[AtomicClaim]) -> dict[str, float]:
    n, df = len(claims), Counter(w for c in claims for w in c.words)
    return {w: math.log((n + 1) / (k + 1)) + 1 for w, k in df.items()}


def similarity(a: AtomicClaim, b: AtomicClaim, idf: dict[str, float]) -> float:
    inter, union = a.words & b.words, a.words | b.words
    den = sum(idf.get(w, 1.0) for w in union)
    return sum(idf.get(w, 1.0) for w in inter) / den if den else 0.0


class Contradictions:
    """Find and classify conflicting figures among the evidence of one question. `nli`: callable(list[(premise, hypothesis)])
    -> list of {entailment, neutral, contradiction}; None = the cached T07 model, False = no NLI."""

    def __init__(self, cfg: dict, nli=None):
        self.cfg, self.regions = cfg, region_map(cfg)
        self.syn = synonym_map(cfg["terminology"]["synonyms"])
        self._nli = nli
        self.threshold = float(cfg["contradictions"]["nli"]["threshold"])

    # -- NLI
    def nli_scores(self, pairs: list[tuple[AtomicClaim, AtomicClaim]]) -> list[dict | None]:
        if self._nli is False or not pairs:
            return [None] * len(pairs)
        fn = self._nli
        if fn is None:
            from ..nlu.nli import nli_batch
            fn = lambda ps: nli_batch(ps, self.cfg)
        texts = [(a.text_norm, b.text_norm) for a, b in pairs]
        res = fn([t for ab in texts for t in (ab, ab[::-1])])      # both directions
        out = []
        for i in range(len(pairs)):
            f, r = res[2 * i], res[2 * i + 1]
            out.append({"contradiction": round(max(f["contradiction"], r["contradiction"]), 4),
                        "entailment": round(min(f["entailment"], r["entailment"]), 4)})
        return out

    def text_conflict(self, premise: str, hypothesis: str) -> dict:
        """Claims without numbers: NLI alone (both directions) decides. {"conflict": bool, "contradiction": p}."""
        p = self.nli_scores_text([(premise, hypothesis)])[0]
        return {"conflict": p["contradiction"] >= self.threshold, **p}

    def nli_scores_text(self, pairs: list[tuple[str, str]]) -> list[dict]:
        fn = self._nli
        if fn is None:
            from ..nlu.nli import nli_batch
            fn = lambda ps: nli_batch(ps, self.cfg)
        res = fn([t for ab in pairs for t in (ab, ab[::-1])])
        return [{"contradiction": round(max(res[2 * i]["contradiction"], res[2 * i + 1]["contradiction"]), 4),
                 "entailment": round(min(res[2 * i]["entailment"], res[2 * i + 1]["entailment"]), 4)} for i in range(len(pairs))]

    # -- claims and pairs
    def claims(self, chunks: list[dict], docs: dict[str, dict]) -> list[AtomicClaim]:
        seen, out = set(), []
        for ch in chunks:
            for c in claims_in_chunk(to_chunk(ch), docs.get(ch["doc_id"]), self.cfg):
                key = (_WS.sub(" ", c.sentence.lower()), c.raw)
                if key not in seen:                                   # overlapping chunks repeat sentences
                    seen.add(key)
                    out.append(c)
        return out

    def _copies(self, a: AtomicClaim, b: AtomicClaim, docs: dict[str, dict]) -> bool:
        if a.doc_id == b.doc_id:
            return False
        da, db = docs.get(a.doc_id) or {}, docs.get(b.doc_id) or {}
        link = lambda d: {x for x in (d.get("duplicate_of"), (d.get("meta") or {}).get("near_duplicate_of")) if x}
        return b.doc_id in link(da) or a.doc_id in link(db)

    def candidate_pairs(self, question: str | None, claims: list[AtomicClaim], docs: dict[str, dict]):
        """(a, b, score, alike) for comparable claims of different chunks, best first. Question-guided: only claims whose sentence
        holds enough of the question's words (idf-weighted), the best `per_chunk` of each chunk, and sentences that read alike."""
        from ..retrieval.bm25 import tokenize
        pc = self.cfg["contradictions"]["pairing"]
        stop = {w.lower() for w in self.cfg["retrieval"]["bm25"]["stopword_list"]}
        idf = _words_idf(claims)
        qw = {w for w in tokenize(question or "", stop) if w in idf}
        total = sum(idf[w] for w in qw)
        rel = {id(c): (sum(idf[w] for w in qw & c.words) / total if total else 1.0) for c in claims}
        keep: list[AtomicClaim] = []
        by_chunk: dict[str, list[AtomicClaim]] = {}
        for c in claims:
            if rel[id(c)] >= float(pc["min_relevance"]):
                by_chunk.setdefault(c.chunk_id, []).append(c)
        for cs in by_chunk.values():
            keep += sorted(cs, key=lambda c: -rel[id(c)])[: int(pc["per_chunk"])]
        out = []
        for i, a in enumerate(keep):
            for b in keep[i + 1:]:
                if a.chunk_id == b.chunk_id or a.kind != b.kind or a.unit != b.unit or self._copies(a, b, docs):
                    continue
                s = similarity(a, b, idf)
                joint = (bool(qw) and total > 0 and sum(idf[w] for w in qw & (a.words | b.words)) / total >= float(pc["joint_coverage"])
                         and entity_relation(a, b, self.regions) != "different")      # together they answer the question
                if s >= float(pc["min_similarity"]) or joint:
                    out.append((a, b, (s + (rel[id(a)] + rel[id(b)]) / 2) / 2, s >= float(pc["min_similarity"])))
        return sorted(out, key=lambda t: -t[2])

    # -- findings
    def finding(self, a: AtomicClaim, b: AtomicClaim, nli: dict | None = None) -> dict | None:
        r = classify(a, b, self.cfg, self.regions)
        if r["kind"] is None:
            return None
        f = {"kind": r["kind"], "rule": r["rule"], "reason": r["reason"], "note": r["note"],
             "a": a.to_dict(), "b": b.to_dict(), "nli": nli}
        return f

    def run(self, question: str | None, chunks: list[dict], docs: dict[str, dict]) -> dict:
        """{"findings": [...], "n_claims", "n_pairs", "note", "uncertainty": [...]}. No conflict = findings [] and a note."""
        claims = self.claims(chunks, docs)
        pairs = self.candidate_pairs(question, claims, docs)
        found, seen = [], set()
        for a, b, score, alike in pairs:
            r = classify(a, b, self.cfg, self.regions)
            key = tuple(sorted([(a.chunk_id, a.q_span), (b.chunk_id, b.q_span)]))
            if r["kind"] is None or key in seen:
                continue
            if r["kind"] == "genuine" and not alike:      # related to the question, but worded unlike: no evidence of one measure
                continue
            seen.add(key)
            found.append((a, b, score, r))
        best: dict[tuple, tuple] = {}              # one finding per pair of sentences: the closest values (the comparable figures), then the best-scored
        for t in found:
            a, b = t[0], t[1]
            key = (a.chunk_id, a.span, b.chunk_id, b.span)
            closeness = -abs(math.log(max(abs(a.value), 1e-12) / max(abs(b.value), 1e-12)))
            if key not in best or (closeness, t[2]) > best[key][0]:
                best[key] = ((closeness, t[2]), t)
        found = [v[1] for v in best.values()]
        order = {k: i for i, k in enumerate(KINDS)}
        found.sort(key=lambda t: (order[t[3]["kind"]], -t[2]))
        found = found[: int(self.cfg["contradictions"]["pairing"]["max_findings"])]
        scores = self.nli_scores([(a, b) for a, b, _, _ in found])
        findings = []
        for (a, b, score, r), n in zip(found, scores):
            f = {"kind": r["kind"], "rule": r["rule"], "reason": r["reason"], "note": r["note"], "score": round(score, 4),
                 "a": a.to_dict(), "b": b.to_dict(), "nli": n}
            findings.append(f)
        unc = []
        for f in findings:
            ids = f"{f['a']['chunk_id']} vs {f['b']['chunk_id']}"
            if f["kind"] == "genuine" and f["nli"] and f["nli"]["contradiction"] < self.threshold:
                unc.append(f"{ids}: the figures differ ({f['a']['raw']} vs {f['b']['raw']}) but NLI does not see a contradiction "
                           f"(p={f['nli']['contradiction']:.2f}); treat the conflict as unconfirmed")
            if f["kind"] == "genuine":
                da, db = (docs.get(f["a"]["doc_id"]) or {}).get("date"), (docs.get(f["b"]["doc_id"]) or {}).get("date")
                if (f["a"]["period"] is None or f["b"]["period"] is None) and da != db:
                    f["caveats"] = [f"a period is not stated in {'both sentences' if f['a']['period'] is None and f['b']['period'] is None else 'one sentence'} "
                                    f"and the documents are dated {da} and {db}: a period difference is not excluded"]
                    unc.append(f"{ids}: " + f["caveats"][0])
            if f["kind"] == "period" and "doc" in {(f['a']['period'] or {}).get('src'), (f['b']['period'] or {}).get('src')}:
                unc.append(f"{ids}: a period was read from a document date (present-tense sentence)")
        note = None
        if not findings:
            note = (f"No conflicting or differing figures found: {len(claims)} claims from {len(chunks)} chunks, "
                    f"{len(pairs)} comparable pairs, none with different values.")
        return {"findings": findings, "n_claims": len(claims), "n_pairs": len(pairs), "note": note, "uncertainty": unc}


def to_items(findings: list[dict], threshold: float) -> list[dict]:
    """Findings as Answer.conflicting_evidence items: {"claims": [Claim, Claim], "kind": ..., + reason, values, nli, note}.
    Claim.status is "conflicting" for a genuine conflict and "supported" for a difference that is explained (period, entity,
    scope, terminology); Claim.sources are chunk ids (doc_id#n)."""
    items = []
    for f in findings:
        p = (f["nli"] or {}).get("contradiction")
        genuine = f["kind"] == "genuine"
        conf = (p if p is not None else 0.5) if genuine else 1.0
        cl = [Claim(text=f[s]["sentence"], sources=[f[s]["chunk_id"]], status="conflicting" if genuine else "supported",
                    confidence=round(conf, 4)) for s in ("a", "b")]
        items.append({"claims": cl, "kind": f["kind"], "reason": f["reason"], "values": [f["a"]["raw"], f["b"]["raw"]],
                      "nli": f["nli"], "note": f["note"]})
    return items


def fill_answer(answer: Answer, result: dict, threshold: float) -> Answer:
    """T09's part of the Answer: conflicting_evidence + trace["contradictions"]. Other sections are not touched; the
    uncertainty notes are left in the trace for T10 to merge."""
    answer.conflicting_evidence = to_items(result["findings"], threshold)
    answer.trace["contradictions"] = {"n_claims": result["n_claims"], "n_pairs": result["n_pairs"], "note": result["note"],
                                      "uncertainty": result["uncertainty"],
                                      "kinds": dict(Counter(f["kind"] for f in result["findings"]))}
    return answer


def render(result: dict) -> str:
    out = []
    for f in result["findings"]:
        n = f["nli"]
        out.append(f"[{f['kind'].upper()}] {f['reason']}" + (f"  (NLI contradiction {n['contradiction']:.2f})" if n else ""))
        for s in ("a", "b"):
            c = f[s]
            out.append(f"   {c['chunk_id']}  {c['raw']}  subject={c['subject']}  period={_fmt_period(c['period'])}  "
                       f"qualifiers={c['qualifiers'] or '-'}\n      {c['sentence'][:260]}")
        if f["note"]:
            out.append(f"   note: {f['note']}")
    if result["note"]:
        out.append(result["note"])
    out += [f"uncertainty: {u}" for u in result["uncertainty"]]
    return "\n".join(out)


# ---- CLI -------------------------------------------------------------------------------------------
def load_chunks(cfg: dict, chunk_ids: list[str]):
    from pathlib import Path
    from ..ingest.store import Store
    from ..retrieval.base import Corpus
    corpus = Corpus.from_store(Store(Path(cfg["paths"]["index"]) / "store.jsonl"), cfg)
    missing = [c for c in chunk_ids if c not in corpus.id2row]
    if missing:
        raise SystemExit(f"unknown chunk id(s): {missing}")
    return [corpus.raw[corpus.id2row[c]] for c in chunk_ids], corpus.docs


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chunks", nargs="+", required=True, help="chunk ids (doc#n)")
    ap.add_argument("--question", help="guide the pairing by this question")
    ap.add_argument("--values", nargs=2, metavar=("A", "B"), help="compare exactly these two values as written (first chunk, last chunk)")
    ap.add_argument("--no-nli", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    chunks, docs = load_chunks(cfg, a.chunks)
    eng = Contradictions(cfg, nli=False if a.no_nli else None)
    if a.values:
        ca, cb = eng.claims(chunks[:1], docs), eng.claims(chunks[-1:], docs)
        pick = lambda cs, v: next((c for c in cs if c.raw == v), None)
        x, y = pick(ca, a.values[0]), pick(cb, a.values[1])
        if not (x and y):
            raise SystemExit(f"value not found as a claim: {a.values[0]!r} in {a.chunks[0]}: {x is not None}, "
                             f"{a.values[1]!r} in {a.chunks[-1]}: {y is not None}")
        f = eng.finding(x, y, eng.nli_scores([(x, y)])[0])
        res = {"findings": [dict(f, score=1.0)] if f else [], "n_claims": 2, "n_pairs": 1, "uncertainty": [],
               "note": None if f else "No difference between these two values."}
    else:
        res = eng.run(a.question, chunks, docs)
    print(json.dumps(res, indent=1, ensure_ascii=False) if a.json else render(res))


if __name__ == "__main__":
    main()
