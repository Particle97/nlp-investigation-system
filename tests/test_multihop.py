"""T08 multi-hop tests: toy corpus, fake embedder, fake LLM and fake intent model (CPU, seconds, no downloads)."""
import json

import pytest

from nlpinv.reasoning import multihop as mh
from nlpinv.reasoning.multihop import Hop, MultiHop, Rules, SubQuestion
from nlpinv.retrieval.base import Corpus
from nlpinv.retrieval.bm25 import BM25Retriever
from nlpinv.retrieval.dense import DenseRetriever
from nlpinv.retrieval.graph import GraphRetriever
from nlpinv.retrieval.router import Router
from nlpinv.schema import Hit
from tests.test_retrieval import FakeEmbed, base_cfg, cfg, chunk, doc  # noqa: F401  (fixtures)


def _chunk(cid, text, period, ents, rels=()):
    # entity offsets are computed from the text so the toy data cannot drift
    out = []
    for t, label, extra in ents:
        s = text.index(t)
        out.append({"text": t, "label": label, "start": s, "end": s + len(t), "norm": t, **extra})
    return chunk(cid, text, period, out, list(rels))


def toy_corpus(cfg):
    t22 = "Europe installed 19 GW of new wind capacity in 2022. Growth was slower than planned."
    t23 = "Europe installed 18.3 GW of new wind capacity in 2023. The EU share was larger."
    both = "Summary table for Europe. In 2022 Europe installed 19 GW. In 2023 Europe installed 18.3 GW."
    o0 = "Orsted develops Hornsea 2 off the coast of England."
    o1 = "Orsted also develops Sunrise Wind, a project of 924 MW."
    docs = {d["doc_id"]: d for d in [doc("E", date="2023"), doc("F", date="2024"), doc("S", date="2024"),
                                     doc("O", date="2023"), doc("Z", date="2020")]}
    q = lambda t, s, mw: (t, "QUANTITY", {"norm": f"{mw:g} MW", "norm_value": float(mw), "norm_unit": "MW", "kind": "power"})
    rows = [
        _chunk("E#0", t22, "2022", [("Europe", "GPE", {}), q("19 GW", t22, 19000), ("2022", "DATE", {})]),
        _chunk("F#0", t23, "2023", [("Europe", "GPE", {}), q("18.3 GW", t23, 18300), ("2023", "DATE", {}),
                                    ("EU", "ORG", {"norm": "European Union"})]),
        _chunk("S#0", both, "2023", [("Europe", "GPE", {}), q("19 GW", both, 19000), q("18.3 GW", both, 18300)]),
        _chunk("O#0", o0, None, [("Orsted", "ORG", {}), ("Hornsea 2", "PROJECT", {}), ("England", "GPE", {})],
               [{"head": "Orsted", "rel": "develops", "tail": "Hornsea 2"}]),
        _chunk("O#1", o1, None, [("Orsted", "ORG", {}), ("Sunrise Wind", "PROJECT", {}), q("924 MW", o1, 924)],
               [{"head": "Orsted", "rel": "develops", "tail": "Sunrise Wind"}]),
        chunk("Z#0", "Solar panels and heat pumps in households.", None),
        chunk("Z#1", "Cable laying vessels for subsea connections.", None),
    ]
    return Corpus(rows, docs, cfg)


@pytest.fixture
def router(cfg, tmp_path):
    c = toy_corpus(cfg)
    rs = {"bm25": BM25Retriever(c, cfg, tmp_path), "dense": DenseRetriever(c, cfg, tmp_path, FakeEmbed()),
          "graph": GraphRetriever(c, cfg)}
    for r in rs.values():
        r.sync()
    return Router(rs, cfg)


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, system, user):
        self.calls.append((system, user))
        return self.reply(user) if callable(self.reply) else self.reply


def make(router, cfg, reply='["x"]', intent="semantic"):
    return MultiHop(router, cfg, llm_fn=FakeLLM(reply), intent_fn=lambda q: (intent, {}))


Q12 = "Did Europe's new wind installations rise or fall from 2022 to 2023, and by how much?"


# ---------- detection ----------
@pytest.mark.parametrize("q,cue", [
    ("Which is bigger, Hornsea 2 or Sunrise Wind?", "comparison:which is bigger"),
    ("Solar vs wind costs", "comparison:vs"),
    (Q12, "year_range:2022-2023"),
    ("How much did Europe install, and what is the 2030 target?", "and_clause:what"),
    ("What does the company that develops Hornsea 2 own?", "bridge:the company that"),
])
def test_rule_cues(cfg, q, cue):
    ok, reasons = mh.detect(q, Rules(cfg))
    assert ok and cue in reasons


def test_simple_question_not_detected_unless_model_says_multihop(cfg):
    r = Rules(cfg)
    assert mh.detect("What is the capacity of Hornsea 2?", r) == (False, [])
    ok, reasons = mh.detect("What is the capacity of Hornsea 2?", r, lambda q: ("multihop", {"multihop": 0.9}))
    assert ok and reasons == ["intent_model:multihop"]
    assert mh.detect("solar and wind in Europe", r)[0] is False        # "and" not followed by a new question


# ---------- rule decomposition ----------
def test_year_range_gives_one_subquestion_per_year_and_drops_by_how_much(cfg, router):
    subs = mh.rule_decompose(Q12, Rules(cfg), router.graph.link_spans)
    assert [s.text for s in subs] == ["Europe's new wind installations in 2022?", "Europe's new wind installations in 2023?"]
    assert {s.kind for s in subs} == {"year"}


def test_clause_split_carries_entities_and_drops_too_short_clauses(cfg, router):
    r, link = Rules(cfg), router.graph.link_spans
    subs = mh.rule_decompose("How much capacity does Hornsea 2 have, and what was its electricity output in 2023?", r, link)
    assert [s.kind for s in subs] == ["clause", "clause"]
    assert subs[1].text == "what was its electricity output in 2023 (Hornsea 2)?"
    one = mh.rule_decompose("How much was Hornsea 2 sold for, and when?", r, link)
    assert [s.text for s in one] == ["How much was Hornsea 2 sold for?"]          # 'when' alone adds nothing


def test_comparison_splits_per_linked_entity(cfg, router):
    subs = mh.rule_decompose("Compare the capacity of Hornsea 2 and Sunrise Wind", Rules(cfg), router.graph.link_spans)
    assert [s.text for s in subs] == ["the capacity of Hornsea 2?", "the capacity of Sunrise Wind?"]


def test_bridge_pattern_and_max_hops(cfg, router):
    subs = mh.rule_decompose("What other projects does the company that develops Hornsea 2 develop?", Rules(cfg),
                             router.graph.link_spans)
    assert [(s.kind, s.text) for s in subs] == [("bridge-1", "Which company develops Hornsea 2?"),
                                                ("bridge-2", "What other projects does #1 develop?")]
    many = mh.rule_decompose("What does Alpha produce yearly, and what does Beta produce yearly, and what does Gamma produce yearly?",
                             Rules(cfg), None, max_hops=2)
    assert len(many) == 2


def test_placeholder_must_point_backwards(cfg):
    subs = mh._clean([SubQuestion("Which company built #2 here?", "llm"), SubQuestion("Which turbines does X use?", "llm")],
                     Rules(cfg), 3)
    assert [s.text for s in subs] == ["Which turbines does X use?"]


# ---------- LLM output parsing ----------
def test_parse_llm():
    assert mh.parse_llm('Sure: ["a b c?", "d e f?"] done') == ["a b c?", "d e f?"]
    assert mh.parse_llm("1. first one\n2) second one") == ["first one", "second one"]
    assert mh.parse_llm("[sub-question 1]: no json here") is None
    assert mh.parse_llm("nothing") is None


# ---------- merging ----------
def H(*ids):
    return [Hit(c, 1.0, "fused") for c in ids]


def test_interleave_round_robin_dedup_and_budget():
    out = mh.interleave([H("a", "b", "c"), H("x", "a", "y"), H("p")], 5)
    assert [h.chunk_id for h in out] == ["a", "x", "p", "b", "c"]
    assert all(h.retriever == "multihop" for h in out) and out[0].score > out[-1].score


def test_rrf_merge_is_weighted_rrf(cfg):
    cfg["multihop"]["rrf_hop_weights"] = {"original": 2.0, "sub": 1.0}
    hops = [Hop(0, "q", H("a", "b"), 0.0), Hop(1, "s", H("b", "c"), 0.0)]
    got = {h.chunk_id: h.score for h in mh.merge_hops(hops, 3, "rrf", cfg)}
    k = cfg["retrieval"]["rrf_k"]
    assert got["b"] == pytest.approx(2 / (k + 2) + 1 / (k + 1)) and got["a"] == pytest.approx(2 / (k + 1))


def test_fallback_uses_retrieved_docs_only():
    hops = [Hop(0, "q", H("A#0", "B#0"), 0.0), Hop(1, "s", H("A#1"), 0.0)]
    merged, why = mh.apply_fallback(hops, H("A#0", "A#1", "B#0"))
    assert why == "no_new_docs" and [h.chunk_id for h in merged] == ["A#0", "B#0"]
    merged, why = mh.apply_fallback(hops, H("A#0", "C#0"))
    assert why is None and [h.chunk_id for h in merged] == ["A#0", "C#0"]


# ---------- end to end on the toy router ----------
def test_run_rules_two_hops_trace_and_provenance(cfg, router):
    cfg["multihop"]["fallback_new_docs"] = False      # the toy hop 0 already finds every doc (fallback tested below)
    trace = {}
    res = make(router, cfg).run(Q12, k=4, decomposer="rules", trace=trace)
    assert res.detected and res.fallback is None and res.decomposer == "rules"
    assert [h.hop for h in res.hops] == [0, 1, 2]
    assert len(trace["retrieval"]) == 3                                          # one Router.search entry per hop
    assert [e["query"] for e in trace["retrieval"]] == [h.query for h in res.hops]
    assert len(res.merged) <= 4
    docs = {c.split("#")[0] for c in res.evidence}
    assert {"E", "F"} <= docs
    for cid, prov in res.provenance.items():
        for p in prov:
            assert [h.chunk_id for h in res.hops[p["hop"]].hits][p["rank"] - 1] == cid
    tm = trace["multihop"]
    assert [s["text"] for s in tm["sub_questions"]] == [h.query for h in res.hops[1:]]
    json.dumps(tm)                                                                # trace is JSON-serialisable


def test_not_detected_is_single_shot(cfg, router):
    trace = {}
    m = make(router, cfg)
    res = m.run("Orsted Hornsea 2 England", k=3, decomposer="llm", trace=trace)
    single = router.search("Orsted Hornsea 2 England", 3)
    assert res.fallback == "not_detected" and res.evidence == [h.chunk_id for h in single]
    assert len(trace["retrieval"]) == 1 and m._llm_fn.calls == []


def test_toy_hop0_finding_all_docs_falls_back_to_single_shot(cfg, router):
    res = make(router, cfg).run(Q12, k=4, decomposer="rules")
    assert res.fallback == "no_new_docs"
    assert res.evidence == [h.chunk_id for h in res.hops[0].hits] and len(res.hops) == 3


def test_llm_decomposition_fallbacks(cfg, router):
    two = make(router, cfg, '["Europe new wind capacity in 2022?", "Europe new wind capacity in 2023?"]')
    r = two.run(Q12, k=4, decomposer="llm")
    assert r.decomposer.startswith("llm:") and [h.query for h in r.hops[1:]] == ["Europe new wind capacity in 2022?",
                                                                                 "Europe new wind capacity in 2023?"]
    bad = make(router, cfg, "I cannot help with that")
    r = bad.run(Q12, k=4, decomposer="llm")
    assert r.decomposer.endswith("->rules") and len(r.hops) == 3 and r.llm_output == "I cannot help with that"
    one = make(router, cfg, f'["{Q12}"]')
    r = one.run(Q12, k=4, decomposer="llm")
    assert r.fallback == "no_decomposition" and len(r.hops) == 1


def test_bridge_entity_resolved_from_hop1(cfg, router):
    res = make(router, cfg).run("What other projects does the company that develops Hornsea 2 develop?", k=3,
                                decomposer="rules")
    b = res.hops[2].sub.bridge
    assert b["entity"] == "Orsted" and b["label"] == "ORG" and b["from_hop"] == 1
    assert res.hops[2].query == "What other projects does Orsted develop?"


def test_llm_bridge_placeholder(cfg, router):
    m = make(router, cfg, '["Which company develops Hornsea 2?", "Which other wind farm does #1 develop?"]')
    res = m.run("What other projects does the company that develops Hornsea 2 develop?", k=3, decomposer="llm")
    assert res.hops[2].query == "Which other wind farm does Orsted develop?"


# ---------- evidence table + single-passage check (read-only) ----------
def test_evidence_table_never_changes_retrieval(cfg, router):
    m = make(router, cfg)
    on = m.run(Q12, k=4, decomposer="rules", evidence_table=True)
    off = m.run(Q12, k=4, decomposer="rules", evidence_table=False)
    assert off.table is None and on.table is not None
    assert [(h.chunk_id, h.score) for h in on.merged] == [(h.chunk_id, h.score) for h in off.merged]
    assert [[x.chunk_id for x in h.hits] for h in on.hops] == [[x.chunk_id for x in h.hits] for h in off.hops]
    assert on.provenance == off.provenance and on.fallback == off.fallback


def test_coverage_heuristic(cfg, router):
    cov = lambda c, q: mh.coverage(c, q, mh.key_entity(q, router), router, cfg)
    assert cov("E#0", "Europe new wind capacity in 2022?")["covers"]
    assert not cov("E#0", "Europe new wind capacity in 2023?")["covers"]          # wrong year
    assert not cov("Z#0", "Europe new wind capacity in 2022?")["covers"]          # no key entity
    v = cov("F#0", "Europe new wind capacity in 2023?")
    assert v["values"][0]["norm_value"] == 18300.0 and "18.3 GW" in v["sentence"]


def test_single_passage_check(cfg, router):
    m = make(router, cfg)
    res = m.run(Q12, k=6, decomposer="rules")
    sp = res.single_passage
    # S#0 holds both years in one chunk but in different sentences: with sentence scope it covers each sub-question
    assert sp["all_sub_questions_covered"]
    assert sp["covers_by_chunk"].get("E#0") == [1] and sp["covers_by_chunk"].get("F#0") == [2]
    if "S#0" in res.evidence:
        assert sp["single_chunk_covers_all"] and "S#0" in sp["covering_single_chunks"]
        assert sp["needs_combined_evidence"] is False
    rows = {r["hop"]: r for r in res.table}
    assert rows[1]["chunks"][0]["covers"] and rows[1]["years"] == ["2022"]


def test_single_passage_needs_combined_when_no_chunk_covers_all(cfg, router):
    m = make(router, cfg)
    res = m.run(Q12, k=6, decomposer="rules")
    keep = [h for h in res.merged if h.chunk_id != "S#0"]
    res.merged = keep
    res.provenance = mh.provenance(res.hops, [h.chunk_id for h in keep])
    mh.add_evidence_table(res, router, cfg)
    assert res.single_passage["needs_combined_evidence"] is True


def test_coverage_ignores_year_ranges_and_digits_in_names(cfg, tmp_path):
    t = "Europe expects 129 GW over 2023-2027. Orsted develops Hornsea 2 off England."
    c = Corpus([_chunk("R#0", t, None, [("Europe", "GPE", {}), ("Orsted", "ORG", {}), ("Hornsea 2", "PROJECT", {}),
                                        ("England", "GPE", {})])],
               {"R": doc("R", date="2024")}, cfg)
    g = GraphRetriever(c, cfg)
    g.sync()
    r = Router({"graph": g}, cfg)
    assert not mh.coverage("R#0", "Europe new wind capacity in 2023?", "Europe", r, cfg)["covers"]   # 2023-2027 is a period
    assert mh.coverage("R#0", "Europe new wind capacity?", "Europe", r, cfg)["covers"]               # 129 GW, no year asked
    assert not mh.coverage("R#0", "Who develops Hornsea 2?", "Hornsea 2", r, cfg)["covers"]          # '2' of the name is no value


def test_bridge_prefers_relation_over_mentions(cfg, tmp_path):
    t0 = "Ofgem regulates Hornsea 2. Ofgem said Ofgem will review Ofgem costs. Orsted develops Hornsea 2."
    t1 = "Orsted also develops Sunrise Wind."
    c = Corpus([_chunk("B#0", t0, None, [("Ofgem", "ORG", {}), ("Hornsea 2", "PROJECT", {}), ("Orsted", "ORG", {})],
                       [{"head": "Orsted", "rel": "develops", "tail": "Hornsea 2"}]),
                _chunk("B#1", t1, None, [("Orsted", "ORG", {}), ("Sunrise Wind", "PROJECT", {})])],
               {"B": doc("B", date="2024")}, cfg)
    g = GraphRetriever(c, cfg)
    g.sync()
    r = Router({"graph": g}, cfg)
    hop = Hop(1, "Which company develops Hornsea 2?", [Hit("B#0", 1.0, "x"), Hit("B#1", 0.5, "x")], 0.0)
    ent_, cands = mh.resolve_bridge(hop, "ORG", r, cfg)
    assert ent_ == "Orsted" and cands[0]["relation"] is True
