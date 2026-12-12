"""Gold chunk mapping + retrieval metrics (toy data, no index)."""
import importlib.util
from pathlib import Path

import pytest

from nlpinv.eval.gold import GoldMapper, merge_adjacent, norm
from nlpinv.eval.metrics import aggregate, doc_recall_at, mrr_at, query_metrics, recall_at
from nlpinv.retrieval.experiments import refuse_test


def _validator():
    p = Path(__file__).resolve().parents[1] / "scripts" / "validate_eval.py"
    spec = importlib.util.spec_from_file_location("validate_eval", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("s", ["Year-\non-year growth", "infra-\n  structure", "“Quoted” – dash—x − 1",
                               "soft­hyphen  and\n\nspaces", "ﬁve ligature", "MiXeD CaSe"])
def test_norm_identical_to_validator(s):
    v = _validator()
    assert norm(s) == v.norm(s) and norm(s, True) == v.norm(s, True)


CH = {  # chunk id -> text; P1#1 starts with the overlap the chunker repeats from the end of P#0
    "P1#0": "Offshore wind grew fast. The lease areas were sold in December 2022, for over",
    "P1#1": "sold in December 2022, for over $750 million in total. Next paragraph.",
    "P1#2": "Infra-\nstructure costs rose in 2023.",
    "Q1#0": "Excerpt: Offshore wind grew fast. The lease areas were",
    "Q1#1": "Unrelated text about solar.",
    "T1#0": "item | value | rank\nNet summer capacity (megawatts) | 2,322 | 49",
}


@pytest.fixture
def mapper():
    ids = list(CH)
    return GoldMapper(ids, [CH[i] for i in ids], [i.split("#")[0] for i in ids])


def test_merge_adjacent_removes_the_overlap():
    a, b = norm(CH["P1#0"]), norm(CH["P1#1"])
    assert merge_adjacent(a, b) == a + b[len("sold in december 2022, for over"):]
    assert merge_adjacent("abc", "xyz") == "abc xyz"                       # no overlap: joined with a space


def test_map_in_doc_span_elsewhere_and_unmatched(mapper):
    q = mapper.map_query({"id": "d1", "type": "exact", "evidence": [
        "P1 :: Offshore wind grew fast",                                     # in P1#0 and, elsewhere, in the excerpt Q#0
        "P1 :: for over $750 million",                                       # within P#1
        "P1 :: were sold in December 2022, for over $750 million",           # crosses P#0 -> P#1
        "P1 :: infrastructure costs rose",                                   # line-break hyphen dropped
        "P1 :: this sentence is not in the corpus",
        "Q1#1",
        "T1 :: Net summer capacity (megawatts) 2,322"]})                     # table cells joined by ' | ' in the chunk
    it = q["items"]
    assert it[0]["in_doc"] == ["P1#0"] and it[0]["elsewhere"] == ["Q1#0"] and it[0]["gold"] == ["P1#0", "Q1#0"]
    assert it[1]["in_doc"] == ["P1#1"] and it[1]["span"] == []
    assert it[2]["in_doc"] == [] and it[2]["span"] == ["P1#0", "P1#1"]
    assert it[3]["in_doc"] == ["P1#2"]
    assert q["unmatched"] == ["P1 :: this sentence is not in the corpus"]  # reported, not skipped
    assert it[5]["gold"] == ["Q1#1"] and q["gold_docs"] == ["P1", "Q1", "T1"]
    assert it[6]["in_doc"] == ["T1#0"]
    with pytest.raises(ValueError):
        mapper.map_item("no separator here")


def test_metrics_hand_computed():
    ranked = ["x", "a", "y", "b", "z", "c", "w", "v", "late"]
    items = [{"a"}, {"b", "b2"}, {"late"}, set()]                         # last item matched no chunk: still counted
    assert recall_at(ranked, items, 5) == pytest.approx(2 / 4)
    assert recall_at(ranked, items, 8) == pytest.approx(2 / 4)            # 'late' is rank 9
    assert mrr_at(ranked, items, 8) == pytest.approx(1 / 2)
    assert mrr_at(["x"], items, 8) == 0.0
    assert doc_recall_at(["D1#3", "D2#0"], {"D2"}, 8) == 1.0 and doc_recall_at(["D1#3"], {"D2"}, 8) == 0.0
    rows = [{"type": "exact", "metrics": query_metrics(["a"], [{"a"}], {"a"})},
            {"type": "semantic", "metrics": query_metrics(["x"], [{"a"}], {"a"})}]
    agg = aggregate(rows)
    assert agg["overall"]["recall@8"] == 0.5 and agg["overall"]["n"] == 2 and agg["by_type"]["exact"]["mrr@8"] == 1.0


def test_experiments_refuse_test_set():
    with pytest.raises(ValueError):
        refuse_test("eval/test.jsonl")
    refuse_test("eval/dev.jsonl")
