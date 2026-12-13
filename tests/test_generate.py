"""T10 generation + answer pipeline on a toy corpus (CPU, seconds, no model download): a scripted fake LLM, a fake NLI and
a fake retriever. Citation parsing, evidence packing, the 5 separate sections, citation repair, retry-then-abstain and
derived differences."""
import re
from types import SimpleNamespace

from nlpinv.eval import generation_eval as GE
from nlpinv.ingest.build import load_config
from nlpinv.reasoning import generate as G
from nlpinv.reasoning.answer import Pipeline, answer_type, aspects, merge_names
from nlpinv.reasoning.verify import Thresholds, Verifier
from tests.test_verify import fake_nli

CFG = load_config("config.yaml")
WORDS = lambda s: len(s.split())


def test_parse_output_maps_citations_and_flags_invalid_ones():
    out = "- South Fork Wind has 12 turbines. [1]\n- It opened in 2024 [2, 3]\n* Made up claim [7]\nINSUFFICIENT"
    cl, insufficient = G.parse_output(out, ["A#0", "B#1", "C#2"])
    assert [c.sources for c in cl] == [["A#0"], ["B#1", "C#2"], []]
    assert cl[2].invalid_cites == [7] and cl[0].text == "South Fork Wind has 12 turbines."
    assert not insufficient
    assert G.parse_output("INSUFFICIENT", ["A#0"]) == ([], True)


def test_pack_evidence_respects_budgets_and_order():
    chunks = [{"chunk_id": f"D{i}#0", "doc_id": f"D{i}", "text": "word " * 50} for i in range(5)]
    block, ids, shown = G.pack_evidence(chunks, {}, WORDS, max_tokens=60, per_chunk_tokens=20)
    assert ids == ["D0#0", "D1#0", "D2#0", "D3#0", "D4#0"][:len(ids)] and 1 <= len(ids) < 5
    assert all(len(s.split()) <= 21 for s in shown) and block.startswith("[1] ")


# ---- toy pipeline ----------------------------------------------------------------------------------------------
TEXTS = {
    "A#0": "South Fork Wind has 12 turbines. South Fork Wind was completed in 2024.",
    "B#0": "Europe installed 19.1 GW of new wind capacity in 2022.",
    "C#0": "Europe installed 18.3 GW of new wind capacity in 2023.",
    "D#0": "Vineyard Wind 1 is located off Massachusetts.",
}


class FakeRouter:
    def __init__(self, order):
        raw = [{"chunk_id": c, "doc_id": c.split("#")[0], "text": t} for c, t in TEXTS.items()]
        self.corpus = SimpleNamespace(raw=raw, id2row={r["chunk_id"]: i for i, r in enumerate(raw)}, docs={})
        self.order = order

    def search(self, q, k=10, trace=None):
        return [SimpleNamespace(chunk_id=c) for c in self.order][:k]


class FakeMultiHop:
    def __init__(self, first, retry_order):
        self.router = FakeRouter(retry_order)
        self.first = first

    def run(self, question, trace=None, **kw):
        return SimpleNamespace(evidence=list(self.first), detected=False, single_passage={})


def pipeline(first, retry_order, outputs):
    script = iter(outputs)
    gen = lambda msgs: {"text": next(script), "prompt_tokens": 10, "new_tokens": 5, "seconds": 0.01}
    ver = Verifier(CFG, nli_fn=fake_nli, thresholds=Thresholds(0.5, 0.6, 0.0))
    return Pipeline(CFG, FakeMultiHop(first, retry_order), "fake", gen_fn=gen, count_tokens=WORDS, verifier=ver)


def test_sections_stay_separate():
    p = pipeline(["A#0", "D#0"], [], ["- South Fork Wind has 12 turbines. [1]\n"
                                      "- South Fork Wind has 12 turbines in total. [1]\n"
                                      "- South Fork Wind was completed by a great team. [1]\n"
                                      "- South Fork Wind has 20 turbines. [1]\n"
                                      "- Seagreen has 114 turbines. [2]"])
    a = p.answer("How many turbines does South Fork Wind have?", threshold=0.5)
    assert [c.text for c in a.supported_facts] == ["South Fork Wind has 12 turbines."]
    assert [c.status for c in a.supported_facts] == ["supported"] and a.supported_facts[0].sources == ["A#0"]
    assert [c.text for c in a.inferences] == ["South Fork Wind has 12 turbines in total."]
    assert a.inferences[0].status == "inferred"
    labels = a.trace["verification"]["labels"]
    assert labels["contradicted"] == 1 and labels["unsupported"] == 3
    assert a.conflicting_evidence == [] and not a.abstained
    assert "dropped" in a.uncertainty and "inferences" in a.uncertainty


def test_citation_repair_moves_a_claim_to_the_chunk_that_supports_it():
    p = pipeline(["D#0", "A#0"], [], ["- South Fork Wind has 12 turbines. [1]"])
    a = p.answer("How many turbines does South Fork Wind have?", threshold=0.5)
    assert a.supported_facts[0].sources == ["A#0"]
    c = a.trace["generation"]["rounds"][0]["claims"][0]
    assert c["repaired_from"] == ["D#0"]


def test_retry_then_abstain():
    p = pipeline(["D#0"], ["C#0"], ["INSUFFICIENT", "INSUFFICIENT"])
    a = p.answer("How many turbines does South Fork Wind have?", threshold=0.5)
    assert a.abstained and a.supported_facts == []
    assert a.trace["retry"]["used"] and a.trace["retry"]["new_chunks"] == ["C#0"]
    assert a.missing_information and "Abstained" in a.uncertainty and "extra retrieval round" in a.uncertainty


def test_retry_recovers():
    p = pipeline(["D#0"], ["A#0"], ["INSUFFICIENT", "- South Fork Wind has 12 turbines. [1]"])
    a = p.answer("How many turbines does South Fork Wind have?", threshold=0.5)
    assert not a.abstained and a.supported_facts[0].sources == ["A#0"]
    assert a.trace["retry"]["coverage_before"] < 0.5 <= a.trace["retry"]["coverage_after"]


def test_derived_difference_is_an_inference_computed_in_python():
    p = pipeline(["B#0", "C#0"], [], ["- Europe installed 19.1 GW of new wind capacity in 2022. [1]\n"
                                      "- Europe installed 18.3 GW of new wind capacity in 2023. [2]"])
    a = p.answer("How did Europe's new wind capacity change from 2022 to 2023?", threshold=0.5)
    assert len(a.supported_facts) == 2
    d = [c for c in a.inferences if "computed" in c.text]
    assert d and "a decrease of 0.8 GW" in d[0].text and sorted(d[0].sources) == ["B#0", "C#0"]


def test_aspects_and_answer_type():
    assert answer_type("How many turbines does it have?", CFG)[0] == "count"
    assert answer_type("Who is developing Empire Wind?", CFG)[0] == "name"
    asp = aspects("How much did Ørsted invest in South Fork Wind in 2023?", CFG, None)
    types = {(a["type"], a["value"]) for a in asp}
    assert ("year", "2023") in types and any(t == "entity" and "South Fork Wind" in v for t, v in types)


def test_abstention_simulation_and_tuning():
    rs = [{"answerable": True, "cov1": 1.0, "cov2": 1.0, "n_sup1": 2, "n_sup2": 2},
          {"answerable": True, "cov1": 0.4, "cov2": 0.8, "n_sup1": 1, "n_sup2": 2},
          {"answerable": False, "cov1": 0.3, "cov2": 0.3, "n_sup1": 1, "n_sup2": 1},
          {"answerable": False, "cov1": 0.0, "cov2": 0.0, "n_sup1": 0, "n_sup2": 0}]
    assert [GE.abstains(r, 0.5) for r in rs] == [False, False, True, True]
    best = GE.tune_tau(rs, [0.0, 0.25, 0.5, 0.75, 1.0])
    assert best["balanced_accuracy"] == 1.0 and best["false_abstention_rate"] == 0.0
    assert re.match(r"^0\.(25|5)$", str(best["tau"]))


def test_adjacent_name_words_are_one_aspect():
    assert merge_names("Rhode Island's price in EIA's profile", ["Rhode", "Island", "EIA"]) == ["Rhode Island", "EIA"]
    assert merge_names("lease areas in the Gulf of Mexico drove", ["Gulf", "Mexico"]) == ["Gulf of Mexico"]
    asp = aspects("What was the average retail electricity price in Rhode Island in 2024?", CFG, None)
    assert ("entity", "Rhode Island") in {(a["type"], a["value"]) for a in asp}


# ---- regression: inference moves need one prose evidence sentence holding every figure (dev d022, d014) ----------------
def test_inference_rejects_a_chunk_boundary_fragment():
    # d022: the chunk starts mid-sentence; 4.6 GW is bioenergy's (subject in the previous chunk), 2024 is in another sentence
    from nlpinv.reasoning.verify import inference_sentence
    chunk = ("by 4.6 GW (+3.2%), and geothermal energy by 0.4 GW (+2.5%). Solar and wind energy continued to dominate "
             "renewable capacity expansion, jointly accounting for 96.6% of all net renewable additions in 2024.")
    assert inference_sentence("Global renewable power capacity grew by 4.6 GW in 2024.", [chunk], CFG) is None


def test_inference_rejects_chart_numbers_and_figures_split_across_sentences():
    # d014: chart numbers glued to prose; 344 MW belongs to a Danish sentence without a year
    from nlpinv.reasoning.verify import inference_sentence
    chunk = ("543 525 54 397 331 275 262 203 730 Germany 21% NL 13% UK 8% Wind Power in 2023 Italy installed 525 MW of "
             "onshore wind power capacity in 2023. In Denmark, Vesterhav Nord and Vesterhav Syd were commissioned adding "
             "344 MW of new offshore wind capacity. With 54 MW of onshore wind, total capacity additions amounted to 396 MW.")
    assert inference_sentence("The UK installed 344 MW of new offshore wind capacity in 2023.", [chunk], CFG) is None
    assert inference_sentence("The UK had 54 MW of onshore wind capacity in 2023.", [chunk], CFG) is None
    ok = inference_sentence("Denmark added 344 MW of new offshore wind capacity.", [chunk], CFG)
    assert ok and ok.startswith("In Denmark")


def test_pipeline_drops_an_inference_without_a_supporting_sentence():
    TEXTS["E#0"] = "by 4.6 GW (+3.2%), and geothermal energy by 0.4 GW. Renewable additions were a record in 2024."
    try:
        p = pipeline(["E#0"], [], ["- Global renewable power capacity grew by 4.6 GW in 2024. [1]"])
        a = p.answer("How much did global renewable capacity grow in 2024?", threshold=0.0)
        c = a.trace["generation"]["rounds"][0]["claims"][0]
        assert a.inferences == [] and c["inference_rejected"]
    finally:
        del TEXTS["E#0"]


def test_claim_without_numbers_is_never_an_inference():
    # dev d006: 0 of 4 number-less inference moves were correct -> such claims are supported or dropped
    p = pipeline(["A#0"], [], ["- South Fork Wind was completed by a great team. [1]"])
    a = p.answer("Who completed South Fork Wind?", threshold=0.0)
    c = a.trace["generation"]["rounds"][0]["claims"][0]
    assert c["label"] == "unsupported" and not c["inference"] and a.inferences == []
    assert c["inference_rejected"].startswith("no number")
