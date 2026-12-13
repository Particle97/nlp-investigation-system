"""T10 answer pipeline: question -> schema.Answer with 5 separate sections, every claim citing doc_id#chunk.

  retrieve   T08 MultiHop.run (hop 0 = routed single shot; sub-questions when detected)
  generate   local LLM writes cited lines from numbered evidence only (generate.py)
  verify     each line against ITS cited chunks (verify.py: numbers + grounding + normalised NLI; premise = the cited chunks'
             sentences most related to the claim). supported -> supported_facts; unsupported but fully grounded ->
             inferences (flagged); contradicted / ungrounded / uncited -> dropped (kept in trace)
  conflicts  T09 Contradictions.run on the evidence chunks -> conflicting_evidence
  derived    comparison questions: differences computed in Python from two verified figures -> inferences
  coverage   question aspects (asked value type, named entities, years, rare key terms) covered by verified claims;
             uncovered ones -> missing_information. Below verification.coverage.threshold: ONE extra retrieval round for the
             missing aspects, regenerate, re-verify; still below -> abstain (Answer.abstained). RRF scores are never used.
  uncertainty T09 notes + dropped / inferred claims + coverage + retry + T08 single-passage hint
Models (LLM, NLI) and the retriever are injected for tests; nothing here downloads.

CLI: python -m nlpinv.reasoning.answer "question" [--llm small] [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict

from ..schema import Answer, Claim
from . import generate as G
from .verify import Verifier, chunk_item, inference_sentence, names_of, numbers_of

WH = re.compile(r"[a-z]+")


# ---- question aspects ---------------------------------------------------------------------------------
def answer_type(question: str, cfg: dict) -> tuple[str | None, list[str]]:
    """(type, number kinds) of the longest matching cue in verification.coverage.answer_types; (None, []) if none."""
    q = " " + re.sub(r"[^a-z0-9 ]+", " ", question.lower()) + " "
    best = (0, None, [])
    for t, spec in cfg["verification"]["coverage"]["answer_types"].items():
        for cue in spec["cues"]:
            if f" {cue} " in q and len(cue) > best[0]:
                best = (len(cue), t, spec["kinds"])
    return best[1], best[2]


class TextDF:
    """Document frequency of words over the TEXT chunks (PDF/HTML) of the corpus: CSV rows would make every word rare."""
    def __init__(self, texts: list[str], stop: set[str]):
        from ..retrieval.bm25 import tokenize
        self.n = len(texts)
        self.df = Counter(w for t in texts for w in set(tokenize(t, stop)))
        self.stop = stop

    def rare(self, question: str, max_df: float, exclude: set[str]) -> list[str]:
        """Question words in at most max_df of the text chunks (key terms such as 'wholesale', 'impairment')."""
        from ..retrieval.bm25 import tokenize
        out = []
        for w in dict.fromkeys(tokenize(question, self.stop)):
            if w in exclude or w.isdigit() or len(w) < 3:
                continue
            if self.df.get(w, 0) / max(1, self.n) <= max_df:
                out.append(w)
        return out


def aspects(question: str, cfg: dict, df: TextDF | None) -> list[dict]:
    cc = cfg["verification"]["coverage"]
    out = []
    t, kinds = answer_type(question, cfg)
    ignore = {w.lower() for w in cc["ignore_names"]}
    names = merge_names(question, [n for n in names_of(question, cfg) if n.lower() not in ignore])
    if t:
        out.append({"type": "answer", "value": t, "kinds": kinds, "question_names": [_fold(n).strip() for n in names]})
    for n in dict.fromkeys(names):
        out.append({"type": "entity", "value": n})
    years = sorted({d["norm"][:4] for d in numbers_of(question, cfg) if d["kind"] == "date"})
    for y in years:
        out.append({"type": "year", "value": y})
    if df is not None:
        cue_words = {w for spec in cc["answer_types"].values() for cue in spec["cues"] for w in cue.split()}
        excl = ({w.lower() for n in names for w in re.findall(r"[A-Za-z0-9]+", n)} | set(years) | cue_words
                | {w.lower() for w in cc["ignore_terms"]})
        pos = set(cc.get("term_pos", []))
        if pos:                           # content words only: "wholesale", "impairment"; not "drove", "fitted"
            from .. import models
            doc = models.get_spacy(cfg["models"]["spacy"], True)(question)
            excl |= {t.lower_ for t in doc if t.pos_ not in pos}
        for w in df.rare(question, float(cc["rare_term_max_df"]), excl):
            out.append({"type": "term", "value": w})
    return out


def merge_names(question: str, names: list[str]) -> list[str]:
    """Adjacent name words of the question become one name ("Rhode" "Island" -> "Rhode Island", "Gulf of Mexico")."""
    spans, pos = [], 0
    for n in names:
        i = question.find(n, pos)
        if i < 0:
            i = question.find(n)
        if i < 0:
            spans.append([None, None, n]); continue
        spans.append([i, i + len(n), n]); pos = i + len(n)
    spans.sort(key=lambda x: (x[0] is None, x[0] or 0))
    out = []
    for a, b, n in spans:
        if out and a is not None and out[-1][1] is not None and a >= out[-1][1] and question[out[-1][1]:a].strip() in ("", "of"):
            out[-1][1] = b; out[-1][2] = question[out[-1][0]:b]
        elif not out or a is None or out[-1][1] is None or a >= out[-1][1]:
            out.append([a, b, n])
    return list(dict.fromkeys(n for _, _, n in out))


def _fold(s: str) -> str:
    from ..enrich.ner import fold
    return " " + fold(s) + " "


def covered(a: dict, claims: list[dict], cfg: dict) -> bool:
    """claims: verified items {"text", "premise"} (supported only)."""
    from ..enrich.ner import alias_map
    if not claims:
        return False
    if a["type"] == "answer":
        for c in claims:
            if "name" in a["kinds"]:      # a name the question does not already contain ("Who ...?" -> "Avangrid")
                if any(_fold(n).strip() not in a.get("question_names", []) and _fold(n).strip() not in ("the", "a")
                       for n in names_of(c["text"], cfg)):
                    return True
            ks = {q["kind"] for q in numbers_of(c["text"], cfg)}
            if ks & set(a["kinds"]):
                return True
        return False
    if a["type"] == "entity":
        k = _fold(a["value"]).strip()
        am = alias_map(cfg)
        canon = am.get(k)
        for c in claims:
            t = _fold(c["text"] + " " + c["premise"])
            if f" {k} " in t or (canon and any(f" {v} " in t for v, cn in am.items() if cn == canon)):
                return True
        return False
    if a["type"] == "year":
        return any(a["value"] in c["text"] or a["value"] in c["premise"] for c in claims)
    if a["type"] == "term":
        stem = a["value"][:max(4, len(a["value"]) - 2)]
        return any(re.search(rf"\b{re.escape(stem)}", (c["text"] + " " + c["premise"]).lower()) for c in claims)
    return False


def coverage(question_aspects: list[dict], claims: list[dict], cfg: dict) -> dict:
    res = [dict(a, covered=covered(a, claims, cfg)) for a in question_aspects]
    n = len(res)
    score = sum(r["covered"] for r in res) / n if n else (1.0 if claims else 0.0)
    return {"aspects": res, "score": round(score, 4)}


def missing_text(a: dict) -> str:
    if a["type"] == "answer":
        return f"No verified statement gives the asked value ({a['value']})."
    if a["type"] == "entity":
        return f"No verified statement about '{a['value']}' answers the question."
    if a["type"] == "year":
        return f"No verified statement for the year {a['value']}."
    return f"The evidence does not mention '{a['value']}' in a verified statement."


# ---- derived values (T08 hand-off: arithmetic here, from verified figures only) --------------------------
def derived_inferences(question: str, supported: list[dict], cfg: dict) -> list[Claim]:
    phrases = [p.lower() for p in cfg["multihop"]["detect"]["comparison_phrases"]] + ["rise", "fall", "more", "less", "change"]
    ql = " " + question.lower() + " "
    if not any(f" {p} " in ql or f" {p}?" in ql for p in phrases):
        return []
    vals = []
    for c in supported:
        nums = numbers_of(c["text"], cfg)
        dates = [d["norm"][:4] for d in nums if d["kind"] == "date"]
        for q in nums:
            if q["kind"] not in ("date", "number"):
                vals.append((c, q, dates[0] if dates else None))
    for i, (ca, qa, ya) in enumerate(vals):
        for cb, qb, yb in vals[i + 1:]:
            if ca is cb or qa["kind"] != qb["kind"] or qa["norm_unit"] != qb["norm_unit"] or not (ya and yb and ya != yb):
                continue
            (c1, q1, y1), (c2, q2, y2) = sorted([(ca, qa, ya), (cb, qb, yb)], key=lambda t: t[2])
            f = q1["norm_value"] / (q1["value"] * q1.get("scale", 1.0)) if q1["value"] else 1.0     # back to q1's written unit
            diff = (q2["norm_value"] - q1["norm_value"]) / f
            unit = q1["unit"] if q1["kind"] not in ("count", "currency") else q1["norm_unit"]
            pct = 100.0 * (q2["norm_value"] - q1["norm_value"]) / q1["norm_value"] if q1["norm_value"] else float("nan")
            word = "an increase" if diff > 0 else ("a decrease" if diff < 0 else "no change")
            text = (f"From {q1['text']} ({y1}) to {q2['text']} ({y2}): {word} of {abs(diff):.4g} {unit}"
                    + (f" ({pct:+.1f}%)" if not math.isnan(pct) else "") + " (computed from the two cited figures).")
            return [Claim(text=text, sources=sorted(set(c1["sources"]) | set(c2["sources"])), status="inferred",
                          confidence=round(min(c1["entail"], c2["entail"]), 4))]
    return []


# ---- the pipeline --------------------------------------------------------------------------------------
class Pipeline:
    def __init__(self, cfg: dict, multihop, llm_name: str, gen_fn=None, count_tokens=None, verifier: Verifier | None = None,
                 contradictions=None, df: TextDF | None = None):
        self.cfg, self.mh, self.llm_name = cfg, multihop, llm_name
        self.router = multihop.router
        self.corpus = self.router.corpus
        self.gen_fn = gen_fn or (lambda msgs: G.generate(llm_name, msgs, int(cfg["generation"]["max_new_tokens"])))
        self.count_tokens = count_tokens or G.token_counter(llm_name)
        self.verifier = verifier or Verifier(cfg)
        self.contra = contradictions
        self.df = df

    @classmethod
    def load(cls, cfg: dict, llm_name: str | None = None) -> "Pipeline":
        from .contradictions import Contradictions
        from .multihop import MultiHop
        name = llm_name or cfg["models"]["llm"]
        mh = MultiHop.load(cfg, llm_name=name)
        c = mh.router.corpus
        stop = {w.lower() for w in cfg["retrieval"]["bm25"]["stopword_list"]}
        texts = [c.texts[i] for i in range(len(c.texts)) if c.fmts[i] not in ("csv", "json")]
        return cls(cfg, mh, name, contradictions=Contradictions(cfg), df=TextDF(texts, stop))

    def chunk(self, cid: str) -> dict:
        return self.corpus.raw[self.corpus.id2row[cid]]

    # one round: generate from the evidence, verify every claim against its own cited chunks
    def _round(self, question: str, chunk_ids: list[str], timings: dict, tag: str) -> dict:
        chunks = [self.chunk(c) for c in chunk_ids]
        gc = self.cfg["generation"]
        t0 = time.perf_counter()
        evidence, ids, shown = G.pack_evidence(chunks, self.corpus.docs, self.count_tokens, int(gc["max_context_tokens"]),
                                               int(gc["per_chunk_tokens"]))
        out = self.gen_fn(G.build_messages(question, evidence))
        timings[f"{tag}_generate_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        claims, insufficient = G.parse_output(out["text"], ids)
        t1 = time.perf_counter()
        shown_by = dict(zip(ids, shown))
        items, todo = [], []
        item_of = lambda text, srcs: chunk_item(text, [shown_by[s] for s in srcs], self.cfg)
        for c in claims:
            items.append({"text": c.text, "sources": c.sources, "cites": c.cites, "invalid_cites": c.invalid_cites})
            if c.sources:
                todo.append((len(items) - 1, item_of(c.text, c.sources)))
        verdicts = self.verifier.verify_batch([x for _, x in todo]) if todo else []
        for (i, x), v in zip(todo, verdicts):
            self._set(items[i], v, x, [shown_by[c] for c in items[i]["sources"]])
        # citation repair: a claim that fails against the chunk(s) it cites is checked against each other chunk shown to
        # the model; if exactly that chunk supports it, the citation is corrected (logged). Never invents a source.
        if self.cfg["verification"]["policy"].get("repair_citations", False):
            bad = [i for i, it in enumerate(items) if it.get("label") != "supported" and it.get("label") != "contradicted"
                   or (it.get("label") == "contradicted" and it["numbers"] and it["numbers"]["mismatched"])]
            cand = [(i, cid) for i in bad for cid in ids if cid not in items[i]["sources"]]
            vs = self.verifier.verify_batch([item_of(items[i]["text"], [cid]) for i, cid in cand]) if cand else []
            best: dict = {}
            for (i, cid), v in zip(cand, vs):
                if v.label == "supported" and v.features["entail_norm"] > best.get(i, (None, -1))[1]:
                    best[i] = (cid, v.features["entail_norm"], v)
            for i, (cid, _, v) in best.items():
                items[i]["repaired_from"] = items[i]["sources"] or items[i]["invalid_cites"]
                items[i]["sources"] = [cid]
                self._set(items[i], v, item_of(items[i]["text"], [cid]), [shown_by[cid]])
        for it in items:
            if "label" not in it:
                it.update(label="uncited", entail=0.0, contra=0.0, numbers=None, grounding=None, inference=False, premise="")
        timings[f"{tag}_verify_ms"] = round(1000 * (time.perf_counter() - t1), 1)
        return {"evidence_ids": ids, "llm": {k: out[k] for k in out if k != "text"}, "raw_output": out["text"],
                "insufficient": insufficient, "claims": items}

    def _set(self, item: dict, v, x, chunk_texts: list[str]) -> None:
        f = v.features
        inf = v.label == "unsupported" and self.verifier.is_inference(f)
        has_numbers = bool(f["numbers"]["items"])
        sent = inference_sentence(x[0], chunk_texts, self.cfg) if inf and has_numbers else None
        reason = None
        if inf and not has_numbers and self.cfg["verification"]["policy"].get("inferences_need_numbers", True):
            reason = "no number: a claim without figures is supported (NLI) or dropped, never an inference"
        elif inf and sent is None:
            reason = "no prose evidence sentence holds every figure"
        item.update(label=v.label, entail=round(f["entail_norm"], 4), contra=round(f["contra_norm"], 4), numbers=f["numbers"],
                    grounding=f["grounding"], premise=" ".join(dict.fromkeys(x[1])),
                    inference=inf and reason is None and sent is not None, inference_sentence=sent, inference_rejected=reason)

    def answer(self, question: str, threshold: float | None = None, force_retry: bool = False) -> Answer:
        cfg, vc = self.cfg, self.cfg["verification"]
        thr = float(vc["coverage"]["threshold"]) if threshold is None else threshold
        ans = Answer(question=question)
        timings: dict = {}
        t0 = time.perf_counter()
        res = self.mh.run(question, trace=ans.trace)
        timings["retrieve_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        ev_ids = res.evidence
        asp = aspects(question, cfg, self.df)
        r1 = self._round(question, ev_ids, timings, "r1")
        sup = lambda rounds: _dedup([c for r in rounds for c in r["claims"] if c["label"] == "supported"])
        cov1 = coverage(asp, sup([r1]), cfg)
        rounds, cov = [r1], cov1
        if cov1["score"] < thr or force_retry:
            t2 = time.perf_counter()
            miss = [a["value"] for a in cov1["aspects"] if not a["covered"] and a["type"] != "answer"]
            q2 = (question + " " + " ".join(miss)).strip()
            hits = self.router.search(q2, k=int(vc["retry"]["k"]) + len(ev_ids), trace=ans.trace)
            new = [h.chunk_id for h in hits if h.chunk_id not in set(ev_ids)][: int(vc["retry"]["k"])]
            timings["retry_retrieve_ms"] = round(1000 * (time.perf_counter() - t2), 1)
            kept = [s for c in r1["claims"] if c["label"] == "supported" for s in c["sources"]]
            rest = [c for c in ev_ids if c not in kept]
            mix = [x for pair in zip(new, rest) for x in pair] + new[len(rest):] + rest[len(new):]
            r2 = self._round(question, list(dict.fromkeys(kept + mix)), timings, "r2") if new else None
            cov2 = coverage(asp, sup([r1, r2] if r2 else [r1]), cfg)
            ans.trace["retry"] = {"query": q2, "new_chunks": new, "coverage_before": cov1["score"], "coverage_after": cov2["score"],
                                  "used": cov1["score"] < thr}
            if cov1["score"] < thr and r2:
                rounds, cov = [r1, r2], cov2
        supported = sup(rounds)
        all_claims = [c for r in rounds for c in r["claims"]]
        ans.supported_facts = [Claim(c["text"], c["sources"], "supported", c["entail"]) for c in supported]
        if vc["policy"]["inferences"]:
            ans.inferences = [Claim(c["text"], c["sources"], "inferred", c["entail"])
                              for c in _dedup([c for c in all_claims if c.get("inference")])]
        ans.inferences += derived_inferences(question, supported, cfg)
        # conflicting evidence (T09) on the evidence actually shown to the model
        t3 = time.perf_counter()
        ids = list(dict.fromkeys(i for r in rounds for i in r["evidence_ids"]))
        if self.contra is not None:
            from .contradictions import fill_answer
            cres = self.contra.run(question, [self.chunk(i) for i in ids], self.corpus.docs)
            fill_answer(ans, cres, float(cfg["contradictions"]["nli"]["threshold"]))
        timings["contradictions_ms"] = round(1000 * (time.perf_counter() - t3), 1)
        ans.missing_information = [missing_text(a) for a in cov["aspects"] if not a["covered"]]
        ans.abstained = cov["score"] < thr or not supported
        ans.uncertainty = _uncertainty(ans, rounds, cov, thr, res)
        timings["total_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        ans.trace["generation"] = {"llm": self.llm_name, "rounds": rounds, "timings": timings}
        ans.trace["verification"] = {"coverage": cov, "coverage_round1": cov1, "threshold": thr,
                                     "labels": dict(Counter(c["label"] for c in all_claims)),
                                     "inferences": sum(bool(c.get("inference")) for c in all_claims)}
        return ans


def _dedup(claims: list[dict]) -> list[dict]:
    seen, out = set(), []
    for c in claims:
        k = re.sub(r"\W+", " ", c["text"].lower()).strip()
        if k not in seen:
            seen.add(k); out.append(c)
    return out


def _uncertainty(ans: Answer, rounds: list[dict], cov: dict, thr: float, res) -> str:
    notes = []
    if ans.abstained:
        notes.append(f"Abstained: the verified statements cover {cov['score']:.0%} of the question's aspects "
                     f"(threshold {thr:.0%})" + (" even after one extra retrieval round." if len(rounds) > 1 else "."))
    claims = [c for r in rounds for c in r["claims"]]
    dropped = [c for c in claims if c["label"] in ("contradicted", "uncited") or (c["label"] == "unsupported" and not c.get("inference"))]
    if dropped:
        notes.append(f"{len(dropped)} generated statement(s) were dropped: not supported by the evidence they cite.")
    inf = sum(bool(c.get("inference")) for c in claims)
    if inf:
        notes.append(f"{inf} statement(s) are inferences: their figures and names occur in the cited evidence, but the "
                     f"evidence does not state them as written.")
    weak = [c for c in claims if c["label"] == "supported" and c["entail"] < 0.8]
    if weak:
        notes.append(f"{len(weak)} supported statement(s) have entailment below 0.8.")
    notes += ans.trace.get("contradictions", {}).get("uncertainty", [])
    sp = getattr(res, "single_passage", None) or {}
    if res.detected and sp.get("needs_combined_evidence"):
        notes.append("No single passage covers the whole question: the answer combines evidence from several passages.")
    if len(rounds) > 1:
        notes.append("An extra retrieval round was used for aspects the first evidence did not cover.")
    return " ".join(notes)


def to_dict(ans: Answer) -> dict:
    d = asdict(ans)
    return d


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description="Answer a question with verified, cited claims (T10)")
    ap.add_argument("question")
    ap.add_argument("--llm", choices=["default", "small"], default="default")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    name = cfg["models"]["llm_small"] if a.llm == "small" else cfg["models"]["llm"]
    ans = Pipeline.load(cfg, name).answer(a.question)
    if a.json:
        print(json.dumps(to_dict(ans), indent=1, ensure_ascii=False, default=str))
        return
    print(render(ans))


def render(ans: Answer) -> str:
    out = [f"Q: {ans.question}", "ABSTAINED" if ans.abstained else ""]
    sec = [("Supported facts", ans.supported_facts), ("Inferences", ans.inferences)]
    for title, cl in sec:
        out.append(f"\n{title}:")
        out += [f"  - {c.text} [{', '.join(c.sources)}] ({c.confidence:.2f})" for c in cl] or ["  (none)"]
    out.append("\nConflicting evidence:")
    for it in ans.conflicting_evidence:
        out.append(f"  [{it['kind']}] {it['reason']}")
        out += [f"     {c.text[:160]} [{', '.join(c.sources)}]" for c in it["claims"]]
    if not ans.conflicting_evidence:
        out.append("  (none)")
    out.append("\nMissing information:")
    out += [f"  - {m}" for m in ans.missing_information] or ["  (none)"]
    out.append(f"\nUncertainty: {ans.uncertainty or '(none)'}")
    return "\n".join(x for x in out if x is not None)


if __name__ == "__main__":
    main()
