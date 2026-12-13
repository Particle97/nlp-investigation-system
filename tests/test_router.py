"""T06 router + fusion tests: toy data, CPU, seconds (fake embedder, no model is loaded)."""
import json

import pytest

from nlpinv.retrieval.base import Corpus
from nlpinv.retrieval.bm25 import BM25Retriever
from nlpinv.retrieval.dense import DenseRetriever
from nlpinv.retrieval.fusion import cap_rows, fuse, minmax, rrf
from nlpinv.retrieval.graph import GraphRetriever
from nlpinv.retrieval.router import Router, intent_eval
from nlpinv.schema import Hit
from tests.test_retrieval import FakeEmbed, base_cfg, cfg, chunk, doc, toy  # noqa: F401  (fixtures)


def H(*ids, scores=None):
    scores = scores or [float(len(ids) - i) for i in range(len(ids))]
    return [Hit(c, s, "x") for c, s in zip(ids, scores)]


# ---------- fusion ----------
def test_rrf_matches_hand_computation():
    out = rrf({"a": H("x", "y"), "b": H("y", "z")}, {"a": 1.0, "b": 2.0}, k=60)
    got = {h.chunk_id: h.score for h in out}
    assert got["x"] == pytest.approx(1 / 61)
    assert got["y"] == pytest.approx(1 / 62 + 2 / 61)
    assert got["z"] == pytest.approx(2 / 62)
    assert [h.chunk_id for h in out] == ["y", "z", "x"] and all(h.retriever == "fused" for h in out)
    assert [h.chunk_id for h in rrf({"a": H("x"), "b": H("z")}, {"a": 1.0, "b": 0.0})] == ["x"]   # weight 0: ignored


def test_rrf_uses_ranks_not_scores():
    a = rrf({"a": H("x", "y", scores=[1000.0, 1.0]), "b": H("y", "x", scores=[0.9, 0.8])})
    assert a[0].score == pytest.approx(a[1].score)      # same ranks swapped -> tie, whatever the raw scales
    assert [h.chunk_id for h in a] == ["x", "y"]         # tie broken by chunk id (deterministic)


def test_minmax_matches_hand_computation():
    out = minmax({"a": H("x", "y", "z", scores=[10.0, 6.0, 2.0]), "b": H("z", scores=[0.3])}, {"a": 1.0, "b": 0.5})
    got = {h.chunk_id: h.score for h in out}
    assert got["x"] == pytest.approx(1.0) and got["y"] == pytest.approx(0.5)
    assert got["z"] == pytest.approx(0.0 + 0.5 * 1.0)    # one-hit list normalises to 1
    with pytest.raises(ValueError):
        fuse({"a": H("x")}, method="borda")


def test_cap_rows_keeps_at_most_cap_table_rows():
    hits = H("t1", "t2", "p1", "t3", "p2", "p3")
    tab = lambda c: c.startswith("t")
    out, skipped = cap_rows(hits, 4, tab, cap=1)
    assert [h.chunk_id for h in out] == ["t1", "p1", "p2", "p3"] and skipped == 2
    assert [h.chunk_id for h in cap_rows(hits, 3, tab, None)[0]] == ["t1", "t2", "p1"]


# ---------- query analysis ----------
@pytest.fixture
def router(cfg, tmp_path):
    c = toy(cfg)
    rs = {"bm25": BM25Retriever(c, cfg, tmp_path), "dense": DenseRetriever(c, cfg, tmp_path, FakeEmbed()),
          "graph": GraphRetriever(c, cfg)}
    for r in rs.values():
        r.sync()
    return Router(rs, cfg)


@pytest.mark.parametrize("q,intent", [
    ("Who operates Hornsea Two?", "relational"),
    ("Who is the reserve bidder for Hornsea Two?", "relational"),          # who + entity, no relation verb
    ("Which companies own offshore wind farms?", "relational"),            # wh + relation cue, no entity
    ('Where is the phrase "grid connection" used?', "exact"),
    ("What does the AR4 auction cover?", "exact"),                         # code
    ("How many lease areas reached 4,885 MW?", "exact"),                   # non-year number
    ("Offshore wind additions in 2023", "temporal"),                       # a year alone is not a number cue
    ("When did the regulator publish its plan?", "temporal"),
    ("What is the latest offshore trend?", "temporal"),
    ("How does offshore grid planning affect marine habitats?", "semantic"),
    ("What were the areas sold for, and when?", "semantic"),               # 'when' only counts as the first word
])
def test_rule_intents(router, q, intent):
    assert router.classify(q) == intent


@pytest.mark.parametrize("q,intent", [
    ("What does Orsted operate today?", "relational"),                    # cue right after the entity
    ("Is the farm operated by Orsted?", "relational"),                     # passive: entity right after the cue
    ("Offshore grids should be developed carefully across many coastal regions, says Orsted", "semantic"),   # cue far from entity
    ("How should cable routes be connected near sensitive habitats according to Orsted?", "semantic"),
])
def test_relation_cue_must_be_near_an_entity_without_wh(router, q, intent):
    assert router.classify(q) == intent


def test_cue_gap_comes_from_config(router, cfg):
    q = "Offshore grids should be developed carefully across many coastal regions, says Orsted"
    cfg["retrieval"]["router"]["rules"]["cue_entity_max_gap"] = 10
    assert Router(router.retrievers, cfg).classify(q) == "relational"


def test_years_are_not_numbers_and_entity_numbers_are(router):
    c = router.cues("Hornsea 2 capacity in 2023 and 2024")
    assert c["years"] == [2023, 2024] and c["numbers"] == ["2"]
    assert router.fired(c) == ["exact", "temporal"]
    c = router.cues("Did it rise from 2022 to 2023, and by 4,885 MW or 1.5 GW?")
    assert c["years"] == [2022, 2023] and c["numbers"] == ["4,885", "1.5"]   # "2023," is a year, not a number


def test_plan_year_filter_boost_and_secondary_mix(router, cfg):
    p = router.plan("Who operates Hornsea Two in 2023?")
    assert p.intent == "relational" and p.secondary == ["temporal"]
    assert p.filters == {"period": [2023], "period_mode": cfg["retrieval"]["router"]["temporal_mode"]} and p.years == [2023]
    s, sw = cfg["retrieval"]["router"]["strategies"], cfg["retrieval"]["router"]["secondary_weight"]
    assert p.weights["graph"] == pytest.approx(s["relational"]["graph"] + sw * s["temporal"]["graph"])
    assert p.weights["dense"] == pytest.approx(s["relational"]["dense"] + sw * s["temporal"]["dense"])
    assert router.plan("When did the regulator publish?").filters == {}       # temporal word: weight, no year filter
    assert router.plan("AR4 results").cap_tables is False and router.plan("grid planning").cap_tables is True
    assert router.plan("x in 2023", filters={"doc_ids": ["A"]}).filters["doc_ids"] == ["A"]


def test_temporal_mode_comes_from_config(cfg, tmp_path):
    cfg["retrieval"]["router"]["temporal_mode"] = "restrict"
    r = Router({}, cfg)
    assert r.plan("wind in 2023").filters["period_mode"] == "restrict"


def test_intent_fn_and_forced_intent_replace_the_rules(router, cfg):
    r = Router(router.retrievers, cfg, intent_fn=lambda q: ("default", 0.9))
    p = r.plan("Who operates Hornsea Two?")
    assert p.intent == "default" and p.intent_source == "model" and p.secondary == ["relational"]
    assert router.plan("grid planning", intent="exact").intent_source == "given"
    with pytest.raises(ValueError):
        router.plan("x", intent="nonsense")


# ---------- search ----------
def test_routed_search_writes_trace_and_uses_graph(router):
    trace = {"sub_queries": []}
    hits = router.search("Who operates Hornsea Two?", 3, trace=trace)
    assert hits[0].chunk_id == "A#0" and all(h.retriever == "fused" for h in hits)
    e = trace["retrieval"][0]
    assert e["intent"] == "relational" and e["intent_source"] == "rules" and e["fusion"] == "rrf"
    assert e["weights"]["graph"] > e["weights"]["bm25"] and e["retrievers"]["graph"]["top"][0] == "A#0"
    assert e["cues"]["entities"] == ["Hornsea 2"] and e["top"] == [h.chunk_id for h in hits]
    router.search("offshore wind pipeline", 3, trace=trace)
    assert len(trace["retrieval"]) == 2 and trace["sub_queries"] == []          # one entry per call, rest untouched


@pytest.mark.parametrize("q,period", [
    ("UK offshore target for 2030", None),                  # target year: no period filter/boost
    ("Offshore wind outlook 2023-2027", None),             # year range
    ("Offshore wind installed in 2023", [2023]),
    ("Did installations rise from 2022 to 2023 in 2023?", [2023]),   # "2022 to 2023" is a range, the last 2023 is not
])
def test_question_years_read_like_chunk_periods(router, q, period):
    p = router.plan(q)
    assert p.filters.get("period") == period and p.years == (period or [])
    assert p.cues["years"] and "temporal" in [p.intent] + p.secondary   # the year still makes the question temporal


def test_year_query_boosts_matching_period_without_dropping_others(router):
    hits = [h.chunk_id for h in router.search("solar capacity offshore wind in 2022", 10)]
    assert hits[0] == "B#0" and "C#0" in hits                                  # boost: undated chunk still there


def test_baselines(router):
    for s in ("bm25", "dense"):
        hits = router.search("offshore wind pipeline", 3, strategy=s)
        assert hits and all(h.retriever == s for h in hits)
    trace = {}
    for s in ("hybrid", "hybrid_minmax"):
        assert router.search("offshore wind in 2023", 3, strategy=s, trace=trace)
    for e in trace["retrieval"]:
        assert e["weights"] == {"bm25": 1.0, "dense": 1.0} and e["filters"] == {} and e["table_row_cap"] is None
        assert "graph" not in e["retrievers"]
    assert [e["fusion"] for e in trace["retrieval"]] == ["rrf", "minmax"]
    with pytest.raises(ValueError):
        router.search("x", 3, strategy="magic")


def test_table_rows_capped_except_for_exact(cfg, tmp_path):
    docs = {"T": doc("T", "pdf", date="2023"), "S": doc("S", "csv", date="2023")}
    rows = [chunk(f"S#{i}", f"Germany offshore wind capacity row {i}", "2023") for i in range(6)]
    rows.append(chunk("T#0", "Germany expanded offshore wind capacity strongly", "2023"))
    c = Corpus(rows, docs, cfg)
    rs = {"bm25": BM25Retriever(c, cfg, tmp_path), "dense": DenseRetriever(c, cfg, tmp_path, FakeEmbed())}
    for r in rs.values():
        r.sync()
    router = Router(rs, cfg)
    cap = cfg["retrieval"]["router"]["table_row_cap"]
    sem = router.search("Germany offshore wind capacity", 5, intent="semantic")
    assert sum(h.chunk_id.startswith("S#") for h in sem) == cap and "T#0" in [h.chunk_id for h in sem]
    ex = router.search("Germany offshore wind capacity", 5, intent="exact")
    assert sum(h.chunk_id.startswith("S#") for h in ex) > cap                  # exact: no cap
    assert router.search("qqq zzz", 5, strategy="bm25") == []                  # no candidates


def test_intent_eval_maps_types_and_writes_report(router, tmp_path):
    p = tmp_path / "mini.jsonl"
    qs = [("q1", "relational", "Who operates Hornsea Two?"), ("q2", "temporal", "Offshore wind in 2023"),
          ("q3", "semantic", "AR4 results"), ("q4", "multihop", "How do grids work?")]
    p.write_text("\n".join(json.dumps({"id": i, "type": t, "question": q}) for i, t, q in qs), encoding="utf-8")
    res = intent_eval(router, str(p), str(tmp_path))
    assert res["n"] == 4 and res["n_routable"] == 3
    assert res["accuracy_routable"] == pytest.approx(2 / 3, abs=1e-3) and res["accuracy_all"] == 0.5
    assert res["confusion"]["semantic"] == {"exact": 1} and res["confusion"]["default"] == {"semantic": 1}
    assert (tmp_path / "router_intent_mini.json").exists()
