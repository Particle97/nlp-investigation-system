"""Shared number parser (T10): units, scales, the 'm' rule, counts, labels, and its use by T04 NER. Pure, CPU, no downloads."""
import pytest

from nlpinv import numbers as N
from nlpinv.enrich.ner import rule_entities, rules_hash
from nlpinv.ingest.build import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def one(text, cfg, kind=None):
    out = N.parse(text, cfg)
    assert len(out) == 1, out
    if kind:
        assert out[0]["kind"] == kind, out
    return out[0]


def test_m_is_million_only_after_a_currency(cfg):
    e = one("£5m", cfg, "currency")
    assert (e["norm_value"], e["norm_unit"], e["value"], e["scale"]) == (5e6, "GBP", 5.0, 1e6)
    e = one("GBP 5m", cfg, "currency")
    assert e["norm_value"] == 5e6
    e = one("5 m", cfg, "length")
    assert (e["norm_value"], e["norm_unit"]) == (5.0, "m")
    e = one("a 280 m rotor", cfg, "length")
    assert e["norm_value"] == 280.0
    assert N.parse("5 million", cfg)[0]["kind"] == "number"            # not metres
    assert N.parse("3 months", cfg) == [] or N.parse("3 months", cfg)[0]["kind"] == "number"


@pytest.mark.parametrize("text,kind,value,unit", [
    ("1.3 GW", "power", 1300.0, "MW"), ("1,320 MW", "power", 1320.0, "MW"), ("4 448 GW", "power", 4448000.0, "MW"),
    ("2,400-MW", "power", 2400.0, "MW"), ("489 TWh", "energy", 489e6, "MWh"), ("17%", "percent", 17.0, "%"),
    ("5.3 percentage points", "pp", 5.3, "pp"), ("GBP 1 billion", "currency", 1e9, "GBP"),
    ("$2.1 billion", "currency", 2.1e9, "USD"), ("EUR 3 million", "currency", 3e6, "EUR"), ("$255-million", "currency", 255e6, "USD"),
    ("52 £/MWh", "price", 52.0, "GBP/MWh"), ("USD 0.033/kWh", "price", 33.0, "USD/MWh"), ("24.15 cents/kWh", "price", 241.5, "USD/MWh"),
    ("120 km", "length", 120000.0, "m"), ("58.6 meters", "length", 58.6, "m"), ("300 km2", "area", 300.0, "km2"),
    ("320-kV", "voltage", 320.0, "kV"), ("12 turbines", "count", 12.0, "turbine"), ("17,394 direct jobs", "count", 17394.0, "job"),
    ("1.2 million homes", "count", 1.2e6, "home"), ("32,257", "number", 32257.0, ""),
])
def test_kinds_and_base_units(cfg, text, kind, value, unit):
    e = one(text, cfg, kind)
    assert e["norm_value"] == pytest.approx(value) and e["norm_unit"] == unit


def test_currency_and_price_keep_their_code(cfg):
    out = N.parse("GBP 160 million (EUR 180 million; USD 193 million)", cfg)
    assert [e["norm_unit"] for e in out] == ["GBP", "EUR", "USD"]
    assert one("37.35 £/ MWh", cfg, "price")["norm_unit"] == "GBP/MWh"


def test_years_labels_and_word_internal_digits_are_not_numbers(cfg):
    assert N.parse("in 2023 the market grew", cfg) == []
    assert N.parse("Allocation Round 4 and Figure 31", cfg) == []
    assert N.parse("CO2 and Q4 emissions", cfg) == []
    assert [e["norm_value"] for e in N.parse("2023, 95 contracts", cfg)] == [95.0]


def test_scale_feeds_the_written_precision_interval(cfg):
    from nlpinv.reasoning.normalize import interval
    e = one("GBP 1 billion", cfg)
    lo, hi = interval(e, None, {"rel_tol": 0.0})
    assert (lo, hi) == (0.5e9, 1.5e9)                 # +-half a unit of the last written digit, times the scale
    lo, hi = interval(one("1.3 GW", cfg), None, {"rel_tol": 0.0})
    assert lo <= 1320.0 <= hi                         # 1,320 MW agrees with 1.3 GW at its precision


def test_ner_stores_configured_kinds_only(cfg):
    ents = rule_entities("RWE paid nearly GBP 1 billion for 12 turbines of 1.3 GW, about 32,257 in total.", cfg)
    kinds = [(e["label"], e.get("kind")) for e in ents]
    assert ("QUANTITY", "currency") in kinds and ("QUANTITY", "count") in kinds and ("QUANTITY", "power") in kinds
    assert all(k != "number" for _, k in kinds)       # bare numbers are never stored
    sub = dict(cfg, enrich=dict(cfg["enrich"], ner=dict(cfg["enrich"]["ner"], quantity_kinds=["power"])))
    assert [e.get("kind") for e in rule_entities("GBP 1 billion and 1.3 GW", sub) if e["label"] == "QUANTITY"] == ["power"]


def test_number_config_changes_the_enrichment_cache_key(cfg):
    other = dict(cfg, numbers=dict(cfg["numbers"], count_nouns=["turbine"]))
    assert rules_hash(cfg) != rules_hash(other)


def test_t09_never_compares_different_base_units(cfg):
    from nlpinv.reasoning.contradictions import classify
    from nlpinv.reasoning.normalize import AtomicClaim
    def claim(raw, kind, unit, value):
        return AtomicClaim(chunk_id="X#0", doc_id="X", sentence=raw, span=(0, 1), q_span=(0, 1), raw=raw, kind=kind,
                           value=value, unit=unit, interval=(value, value), bound=None, subject=None, mentions=[],
                           qualifiers={}, period=None, words=set(), text_norm=raw, slots={})
    r = classify(claim("GBP 1 billion", "currency", "GBP", 1e9), claim("USD 2 billion", "currency", "USD", 2e9), cfg)
    assert r["kind"] is None and r["rule"] == "incomparable"
    r = classify(claim("12 turbines", "count", "turbine", 12), claim("20 projects", "count", "project", 20), cfg)
    assert r["rule"] == "incomparable"


def test_price_base_year_and_table_power_are_not_money(cfg):
    assert [e["kind"] for e in N.parse("costs in 2022 USD were high", cfg)] == []
    assert [(e["kind"], e["norm"]) for e in N.parse("prices (2023$/MWh) of 79.8", cfg)] == [("number", "79.8")]
    assert [(e["kind"], e["norm"]) for e in N.parse("USD 42.3kW", cfg)] == [("power", "0.0423 MW")]
    assert one("GBP 2023 million", cfg, "currency")["norm_value"] == 2023e6    # with a scale it is an amount


def test_a_count_does_not_block_a_location_relation(cfg):
    from nlpinv.enrich.relations import regex_relations
    text = "Orsted canceled the 2,400-MW Ocean Wind 1 and 2 projects in New Jersey."
    ents = rule_entities(text, cfg) + [{"label": "GPE", "text": "New Jersey", "start": text.index("New Jersey"),
                                        "end": text.index("New Jersey") + 10, "norm": "New Jersey"}]
    ents.sort(key=lambda e: e["start"])
    trip = {(t["head"], t["rel"], t["tail"])
            for t in regex_relations(text, ents, int(cfg["enrich"]["relations"]["max_gap_words"]), [(0, len(text))])}
    assert ("Ocean Wind 1", "located_in", "New Jersey") in trip
