"""T10 verifier on toy data (CPU, seconds, no model download): a fake NLI stands in for the cross-encoder.
Numbers (1.3 GW = 1,320 MW within written precision; 12 vs 20 turbines), year binding, grounding, the inference policy,
premise selection, threshold tuning, the eval metrics and the --final-test guard."""
import json
import re

import pytest

from nlpinv.eval import verifier_eval as VE
from nlpinv.ingest.build import load_config
from nlpinv.reasoning import verify as V

CFG = load_config("config.yaml")
_W = re.compile(r"[a-z]+")


def fake_nli(pairs):
    """Entailment if every word of the hypothesis (digits ignored) occurs in the premise; 'contradiction' if the premise
    says 'never'; neutral otherwise."""
    out = []
    for p, h in pairs:
        pw, hw = set(_W.findall(p.lower())), set(_W.findall(h.lower()))
        if "never" in pw:
            out.append({"entailment": 0.02, "neutral": 0.08, "contradiction": 0.90})
        elif hw <= pw:
            out.append({"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01})
        else:
            out.append({"entailment": 0.03, "neutral": 0.95, "contradiction": 0.02})
    return out


@pytest.fixture(autouse=True)
def toy_lexicon(monkeypatch):
    """Words the (toy) corpus writes lowercase mid-sentence; the real list is counted from data/index/store.jsonl."""
    monkeypatch.setattr(V, "common_words", lambda cfg: frozenset({"global", "most", "about", "total", "the"}))


TH = V.Thresholds(support=0.5, contradict=0.6, contradict_numeric=0.0)


def verdict(claim, evidence, th=TH, v=V.Variant()):
    ver = V.Verifier(CFG, nli_fn=fake_nli, thresholds=th)
    return ver.verify_batch([(claim, evidence)], v)[0]


def test_gw_vs_mw_within_precision_is_supported():
    r = verdict("Hornsea 2 has a capacity of 1.3 GW.", ["Hornsea 2 has a capacity of 1,320 MW."])
    assert r.features["numbers"]["items"][0]["status"] == "matched"
    assert r.label == "supported"


def test_raw_nli_without_normalisation_misses_the_unit_change():
    # the same pair with numbers compared as text: "gw" is not in the premise -> not entailed by the fake NLI
    r = verdict("Hornsea 2 has a capacity of 1.3 GW.", ["Hornsea 2 has a capacity of 1,320 MW."])
    assert r.features["entail_raw"] < 0.5 <= r.features["entail_norm"]


def test_different_count_is_contradicted():
    r = verdict("South Fork Wind has 20 turbines.", ["South Fork Wind has 12 turbines."])
    assert r.features["numbers"]["mismatched"] == ["20 turbines"]
    assert r.label == "contradicted"
    # without the numeric check the fake NLI sees the same words -> wrongly supported
    assert verdict("South Fork Wind has 20 turbines.", ["South Fork Wind has 12 turbines."],
                   v=V.Variant(numeric=False)).label == "supported"


def test_year_binding_catches_a_figure_moved_to_another_year():
    m = V.match_numbers("By 2023, installations in Europe amounted to 19.1 GW.",
                        "In 2022 installations in Europe amounted to 19.1 GW. We expect 129 GW over 2023-2027.", CFG)
    assert m["mismatched"] == ["19.1 GW"]
    ok = V.match_numbers("Installations grew from 2.5 GW in 2022 to 3.8 GW in 2023.",
                         "In 2022 installations were 2.5 GW. Installations reached 3.8 GW in 2023.", CFG)
    assert not ok["mismatched"] and not ok["absent"]


def test_ungrounded_name_is_unsupported_and_not_an_inference():
    r = verdict("Seagreen has 12 turbines.", ["South Fork Wind has 12 turbines."])
    assert "Seagreen" in r.features["grounding"]["missing"]
    assert r.label == "unsupported"
    assert not V.Verifier(CFG, nli_fn=fake_nli, thresholds=TH).is_inference(r.features)


def test_grounded_neutral_claim_is_an_inference():
    r = verdict("South Fork Wind is the largest project with 12 turbines.", ["South Fork Wind has 12 turbines."])
    assert r.label == "unsupported"
    assert V.Verifier(CFG, nli_fn=fake_nli, thresholds=TH).is_inference(r.features)


def test_sentence_initial_word_and_units_are_not_names():
    assert V.names_of("Global wind capacity additions were 113.2 GW in 2024.", CFG) == []
    assert V.names_of("Most UK capacity is offshore.", CFG) == ["UK"]
    assert V.names_of("Seagreen has 114 turbines.", CFG) == ["Seagreen"]
    assert V.names_of("Ørsted owns 50% of Hornsea 2.", CFG) == ["Hornsea 2", "Ørsted"]
    assert "The" not in V.names_of("The Rhode Island profile shows 2,322 MW.", CFG)
    assert "MW" not in V.names_of("The Rhode Island profile shows 2,322 MW.", CFG)


def test_premise_skips_tables_and_references_and_keeps_order():
    chunk = ("Empire Wind 2024 The Waterways Journal (2020); Ulstein (2020, 2021) SOV Edison Chouest Offshore, Equinor/BP. "
             "“Empire Wind selects Edison Chouest Offshore to provide a vessel.” https://example.org/x. "
             "The Empire Wind project is developed by Equinor and BP. It has a capacity of 2,076 MW.")
    no_ctx = {**CFG, "verification": {**CFG["verification"], "premise_context": 0}}
    ps = V.premise_sentences("Empire Wind is developed by Equinor.", chunk, no_ctx, 3)
    assert ps == ["The Empire Wind project is developed by Equinor and BP.", "It has a capacity of 2,076 MW."]
    ctx = {**CFG, "verification": {**CFG["verification"], "premise_context": 1}}
    ps = V.premise_sentences("Empire Wind is developed by Equinor.", chunk, ctx, 3)   # previous prose sentence prepended,
    assert ps == ["The Empire Wind project is developed by Equinor and BP.",          # never a reference or table row
                  "The Empire Wind project is developed by Equinor and BP. It has a capacity of 2,076 MW."]
    assert V.premise_sentences("anything", "2019 2020 2021 2022 2023 Capacity (GW) 10 20 30", CFG, 3) == []


def test_empty_premise_means_no_nli_and_figures_checked_in_context():
    ver = V.Verifier(CFG, nli_fn=fake_nli, thresholds=TH)
    f = ver.features_batch([("Seagreen has 1,075 MW.", [], "Seagreen 1,075 MW Hornsea 2 1,320 MW")])[0]
    assert f["entail_norm"] == 0.0 and f["numbers"]["items"][0]["status"] == "matched"


def test_tune_finds_a_separating_threshold():
    ver = V.Verifier(CFG, nli_fn=fake_nli)
    items = [("South Fork Wind has 12 turbines.", ["South Fork Wind has 12 turbines."]),
             ("South Fork Wind has 20 turbines.", ["South Fork Wind has 12 turbines."]),
             ("South Fork Wind is large.", ["South Fork Wind has 12 turbines."])]
    gold = ["supported", "contradicted", "unsupported"]
    feats = ver.features_batch(items)
    th, score = V.tune(ver, feats, gold, V.Variant(), VE.macro_f1)
    assert score == 1.0
    assert [ver.decide(f, th) for f in feats] == gold


# ---- evaluation helpers ------------------------------------------------------------------------------------------
def test_metrics_and_bootstrap_are_deterministic():
    gold = ["supported", "unsupported", "contradicted", "supported"]
    pred = ["supported", "supported", "contradicted", "unsupported"]
    m = VE.metrics(gold, pred)
    assert m["accuracy"] == 0.5 and m["contradicted"]["f1"] == 1.0
    assert m["supported_vs_not"]["precision"] == 0.5
    a, b = VE.bootstrap(gold, pred, 50, 7), VE.bootstrap(gold, pred, 50, 7)
    assert a == b and a["accuracy"][0] <= 0.5 <= a["accuracy"][1]


@pytest.mark.parametrize("text,label", [("Supported.", "supported"), ("unsupported", "unsupported"),
                                        ("Contradicted - the evidence says 12", "contradicted"), ("Yes", "supported"),
                                        ("I cannot tell", "unsupported")])
def test_parse_self_check(text, label):
    assert VE.parse_self_check(text) == label


def test_final_test_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(VE, "R", tmp_path)
    monkeypatch.setattr(VE, "FREEZE", tmp_path / "verifier_freeze.json")
    with pytest.raises(SystemExit, match="no freeze file"):
        VE.main(["--final-test"])
    (tmp_path / "verifier_freeze.json").write_text(json.dumps({"state_hash": "0000"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since the freeze"):
        VE.main(["--final-test"])
    (tmp_path / "verifier_freeze.json").write_text(json.dumps({"state_hash": VE.state_hash(CFG)}), encoding="utf-8")
    (tmp_path / "verifier.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="run once"):
        VE.main(["--final-test"])


def test_table_evidence_needs_the_same_kind():
    ver = V.Verifier(CFG, nli_fn=fake_nli, thresholds=TH)
    f = ver.features_batch([("Empire Wind 1 uses 816 turbines.", [], "South Fork Wind (132) Empire Wind 1 (816) Sunrise Wind 1 (924)")])[0]
    assert f["numbers"]["items"][0]["status"] != "matched" and not ver.is_inference(f)
    assert V.match_numbers("It has 62 turbines.", "The 62 machines were installed.", CFG)["items"][0]["status"] == "matched"
