"""T09 on toy data (CPU, seconds, no model download): optional year rules, number intervals, claims, the rule order, pairing,
Answer filling, the empty case and a smoke test on a new two-document toy corpus."""
import re

import pytest

from nlpinv.ingest import dates
from nlpinv.ingest.build import load_config
from nlpinv.reasoning import contradictions as C
from nlpinv.reasoning import normalize as N
from nlpinv.schema import Answer

CFG = load_config("config.yaml")
RULES = CFG["dates"]["period"]
OPT = CFG["contradictions"]["claim_period"]
GPE = ["Sweden", "France", "Denmark", "Europe", "Spain", "Germany", "Hornsea 2", "EU"]


# ---- optional year rules: off unless asked --------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["Capacity reached 12 GW by mid-2023 in Europe.", "In operation since August 2022 it is large.",
                                  "Prices of 52 £/MWh (2012 prices) rose in 2023.", "Up from 4.1 MW in 2022 and its 2023 value.",
                                  "A target of 20 GW by 2030 and 5 GW in 2024.", "Growth of 4% from 2021 to 2022-2024."])
def test_year_rules_default_is_unchanged(text):
    assert dates.period_years(text, RULES) == dates.period_years(text, RULES, options=None, doc_date=None)
    assert dates.period_years(text, RULES) == [y for _, _, y in dates.period_year_spans(text, RULES)]


def test_mid_year_by_cue_and_doc_date():
    t = "Roughly 32 GW by mid-2023 in Europe."
    assert dates.period_years(t, RULES) == []                                      # default: not even matched
    assert dates.period_years(t, RULES, options=OPT, doc_date="2024-02") == ["2023"]   # past status in a 2024 document
    assert dates.period_years(t, RULES, options=OPT, doc_date="2023-01") == []         # still ahead of the document: a target
    assert dates.period_years(t, RULES, options=OPT) == []                             # no document date: stays a target
    assert dates.period_years("Installed by 2030 or earlier.", RULES, options=OPT, doc_date="2024-02") == []   # future target


def test_since_and_price_base_are_not_periods():
    assert dates.period_years("It has run since August 2022.", RULES) == ["2022"]
    assert dates.period_years("It has run since August 2022.", RULES, options=OPT) == []
    assert dates.period_years("It has run since the end of 2022 in 2024.", RULES, options=OPT) == ["2024"]
    assert dates.period_years("52 £/MWh (2012 prices) in 2023", RULES, options=OPT) == ["2023"]
    assert dates.period_years("up from its 2023 value in 2024", RULES, options=OPT) == ["2024"]


def test_period_ranges():
    assert [(y1, y2) for _, _, y1, y2 in dates.period_ranges("over 2023-2027 and 2024-30", RULES)] == [(2023, 2027), (2024, 2030)]


# ---- numbers ---------------------------------------------------------------------------------------------------------
def q(text, label="QUANTITY"):
    m = re.match(r"([\d.,]+)\s*([A-Za-z%]+)?", text)
    num = float(m.group(1).replace(",", ""))
    unit = m.group(2) or ""
    f = {"GW": 1000.0, "MW": 1.0, "TWh": 1e6, "TW": 1e6}.get(unit, 1.0)
    d = {"label": label, "value": num, "unit": unit, "text": text}
    if label == "QUANTITY":
        d.update(norm_value=num * f, norm_unit="MWh" if unit.endswith("Wh") else "MW", kind="energy" if unit.endswith("Wh") else "power")
    return d


def test_written_decimals_and_intervals():
    assert N.written_decimals("1.9 GW", 1.9) == 1 and N.written_decimals("1,386 MW", 1386.0) == 0
    assert N.written_decimals("2 382 GW", 2382.0) == 0 and N.written_decimals("1.386 GW", 1386.0) == 0   # '.' read as thousands
    nums = CFG["contradictions"]["numbers"]
    lo, hi = N.interval(q("1.9 GW"), None, nums)
    assert (round(lo), round(hi)) == (1850, 1950)
    assert N.interval(q("30 GW"), "lower", nums)[1] == float("inf") and N.interval(q("2 GW"), "upper", nums)[0] == -float("inf")
    assert N.bound_of("it will be almost 2 GW", len("it will be almost "), nums["bounds"]) == "upper"
    assert N.bound_of("an overview 30 GW", len("an overview "), nums["bounds"]) is None       # whole words only
    assert N.base_text(q("1.3 GW")) == "1300 MW" and N.base_text(q("17%", "PERCENT") | {"unit": "%"}) == "17%"


def test_open_intervals():
    assert not C.intersects((1750, 1850), (1850, 1950)) and C.intersects((1499.5, 1500.5), (1450, 1550))


# ---- claims ----------------------------------------------------------------------------------------------------------
def chunk(cid, text, period=None):
    ents = [dict(q(m.group(0)), start=m.start(), end=m.end()) for m in re.finditer(r"\d[\d,.]*\s?(?:GW|MW|TWh)", text)]
    ents += [dict(q(m.group(0), "PERCENT") | {"unit": "%"}, start=m.start(), end=m.end()) for m in re.finditer(r"\d+(?:\.\d+)?%", text)]
    ents += [{"label": "GPE", "text": g, "norm": g if g != "EU" else "European Union", "start": m.start(), "end": m.end()}
             for g in GPE for m in re.finditer(rf"\b{re.escape(g)}\b", text)]
    return {"chunk_id": cid, "doc_id": cid.split("#")[0], "text": text, "entities": ents, "period": period}


DOCS = {"A": {"date": "2023-03-01"}, "B": {"date": "2024-03-01"}, "C": {"date": "2023-06-01"}}


def claim(cid, text, raw=None):
    cs = N.claims_in_chunk(chunk(cid, text), DOCS[cid[0]], CFG)
    return next(c for c in cs if raw is None or c.raw == raw)


def test_claim_slots():
    c = claim("A#1", "Sweden installed 1.9 GW of onshore wind in 2022, up from 1.2 GW.", "1.9 GW")
    assert (c.subject, c.value, c.kind) == ("sweden", 1900.0, "power")
    assert c.period["start"] == [2022, None] and c.period["src"] == "sentence"
    assert c.qualifiers == {"segment": ["onshore"], "stage": ["install*"]}
    c2 = claim("A#1", "Sweden installed 1.9 GW of onshore wind in 2022, up from 1.2 GW.", "1.2 GW")
    assert c2.qualifiers.get("segment") is None            # 'onshore' is nearer to 1.9 GW
    assert c2.period["src"] == "sentence"                   # no date in its clause: the sentence's nearest date


def test_present_tense_reads_the_document_date_and_chunk_period_is_off():
    c = claim("A#2", "Today there are 255 GW of wind power installed in Europe.")
    assert c.period["src"] == "doc" and c.period["start"] == [2023, None]
    u = N.claims_in_chunk(chunk("A#3", "Germany has 70 GW of wind power installed.", period="2014"), DOCS["A"], CFG)[0]
    assert u.period is None
    r = claim("B#2", "79% of the new wind capacity built in Europe last year was onshore.")
    assert r.period["start"] == [2023, None] and r.period["src"] == "doc"      # "last year" in a 2024 document


def test_sub_year_periods():
    mid = claim("B#1", "Roughly 32 GW by mid-2023 in Europe.")
    assert mid.period["start"] == [2023, 6] and mid.period["text"] == "mid-2023"
    yr = claim("B#2", "Total offshore capacity was 14.7 GW in 2023.")
    assert N.same_period(mid.period, yr.period) is False                      # a plain year counts as the year's end
    end = claim("B#3", "Capacity was 14.7 GW at the end of 2023.")
    assert N.same_period(end.period, yr.period) is True
    assert N.same_period(claim("A#1", "In operation since August 2022 it has 1 GW in September 2022.", "1 GW").period,
                         claim("A#2", "It had 2 GW in 2022.").period) is False   # a month is not the year's end


def test_table_residue_and_copies_are_skipped():
    assert N.claims_in_chunk(chunk("A#4", "Onshore 12 14 15 16 17 18 19 20 21 22 23 GW"), DOCS["A"], CFG) == []
    eng = C.Contradictions(CFG, nli=False)
    cs = eng.claims([chunk("A#5", "Sweden installed 1.9 GW in 2022."), chunk("A#6", "Sweden installed 1.9 GW in 2022.")], DOCS)
    assert len(cs) == 1                                      # an overlapping chunk repeats the sentence


# ---- the rule order --------------------------------------------------------------------------------------------------
def kind(a, b, **kw):
    return C.classify(claim(*a), claim(*b), CFG)["kind"]


def test_rule_order_each_kind():
    assert kind(("A#1", "Sweden installed 1.9 GW in 2022."), ("B#1", "Sweden installed 2.6 GW in 2023.")) == "period"
    assert kind(("A#1", "Sweden installed 1.9 GW in 2022."), ("A#2", "France installed 1.8 GW in 2022.")) == "entity"
    assert kind(("A#1", "Europe installed 18.3 GW in 2022."), ("A#2", "The EU installed 16.2 GW in 2022.")) == "scope"      # nested
    assert kind(("A#1", "Spain installed 1.7 GW of onshore wind in 2022."), ("A#2", "Spain installed 3.7 GW in 2022.")) == "scope"
    assert kind(("A#1", "Gross installations of 19.1 GW in Europe in 2022."), ("A#2", "Net installations of 18.6 GW in Europe in 2022.")) == "scope"
    assert kind(("A#1", "Spain has 1,500 MW of wind."), ("A#2", "Spain has 1.5 GW of wind.")) == "terminology"
    assert kind(("A#1", "Spain installed almost 2 GW in 2022."), ("A#2", "Spain installed 1.9 GW in 2022.")) == "terminology"
    assert kind(("A#1", "Spain installed over 30 GW in 2022."), ("A#2", "Spain installed 31 GW in 2022.")) == "terminology"
    assert kind(("A#1", "Spain installed 489 TWh in 2022."), ("A#2", "Spain installed 487 TWh in 2022.")) == "genuine"


def test_not_a_difference():
    same = ("A#1", "Spain installed 1.9 GW in 2022."), ("B#1", "Spain installed 1.9 GW in 2022.")
    assert kind(*same) is None                                                  # same value, written the same way
    assert kind(("A#1", "Spain installed 1.5 GW in 2022."), ("B#1", "Spain installed 1,500 MW in 2023.")) is None   # equal, other year
    assert kind(("A#1", "Spain installed 1.5 GW in 2022."), ("A#2", "Spain has 17% of the mix.")) is None            # incomparable
    assert kind(("A#1", "Spain installed 14.7 GW in 2022."), ("A#2", "Spain installed 5 MW in 2022.")) is None        # not the same quantity


def test_unknown_period_or_subject_creates_no_difference():
    # undated vs dated, nameless vs named: nothing says they differ, so the numbers decide
    assert kind(("A#1", "Installed capacity rose to 12 GW."), ("A#2", "Installed capacity rose to 14 GW in 2022.")) == "genuine"
    assert kind(("A#1", "Spain installed 12 GW."), ("A#2", "Installations reached 14 GW.")) == "genuine"


def test_unit_slip_note_and_period_precedes_entity():
    r = C.classify(claim("A#1", "Hornsea 2 has 1,386 MW."), claim("B#1", "Hornsea 2 has 1,386 GW."), CFG)
    assert r["kind"] == "genuine" and "unit slip" in r["note"]
    assert kind(("A#1", "Sweden installed 1.9 GW in 2022."), ("B#1", "France installed 3 GW in 2023.")) == "period"


def test_unknown_terms_still_work_through_units_and_numbers():
    # a made-up technology and region the config has never heard of
    a, b = ("A#1", "The Zorblax grid has 4.0 GW in 2022."), ("B#1", "The Zorblax grid has 4,000 MW in 2022.")
    assert kind(a, b) == "terminology"
    assert kind(a, ("B#2", "The Zorblax grid has 5.0 GW in 2022.")) == "genuine"


# ---- NLI, pairing, Answer --------------------------------------------------------------------------------------------
class FakeNLI:
    """Contradiction if the two sentences carry different numbers; records what it was asked."""
    def __init__(self):
        self.seen = []

    def __call__(self, pairs):
        self.seen += pairs
        nums = lambda s: re.findall(r"\d+", s)
        return [{"contradiction": 0.9, "entailment": 0.05, "neutral": 0.05} if nums(p) != nums(h)
                else {"contradiction": 0.02, "entailment": 0.9, "neutral": 0.08} for p, h in pairs]


def test_nli_sees_base_units_in_both_directions():
    eng = C.Contradictions(CFG, nli=(f := FakeNLI()))
    a, b = claim("A#1", "Hornsea 2 has 1,386 MW."), claim("B#1", "Hornsea 2 has 1,386 GW.")
    s = eng.nli_scores([(a, b)])[0]
    assert s["contradiction"] == 0.9
    assert ("Hornsea 2 has 1386 MW.", "Hornsea 2 has 1386000 MW.") in f.seen and ("Hornsea 2 has 1386000 MW.", "Hornsea 2 has 1386 MW.") in f.seen
    assert eng.text_conflict("Wind is cheap 1.", "Wind is cheap 2.")["conflict"] is True


NEW_CHUNKS = [chunk("A#1", "Sweden installed 1.9 GW of onshore wind in 2022."),
              chunk("A#2", "Denmark had 4.2 GW of offshore wind in 2022."),
              chunk("B#1", "Sweden installed 2.6 GW of onshore wind in 2023."),
              chunk("C#1", "Denmark had 5.1 GW of offshore wind in 2022.")]


def test_smoke_new_documents_one_period_difference_one_genuine_contradiction():
    eng = C.Contradictions(CFG, nli=FakeNLI())
    res = eng.run("How much onshore and offshore wind did Sweden and Denmark install?", NEW_CHUNKS, DOCS)
    kinds = {(f["a"]["subject"], f["kind"]) for f in res["findings"]}
    assert ("sweden", "period") in kinds and ("denmark", "genuine") in kinds and len(res["findings"]) == 2
    assert res["findings"][0]["kind"] == "genuine"                      # genuine conflicts first
    ans = C.fill_answer(Answer(question="q"), res, 0.5)
    items = {i["kind"]: i for i in ans.conflicting_evidence}
    g, p = items["genuine"], items["period"]
    assert [c.status for c in g["claims"]] == ["conflicting"] * 2 and [c.status for c in p["claims"]] == ["supported"] * 2
    assert {s for c in g["claims"] for s in c.sources} == {"A#2", "C#1"}      # doc_id#chunk citations
    assert ans.supported_facts == [] and ans.inferences == [] and ans.trace["contradictions"]["kinds"] == {"genuine": 1, "period": 1}


def test_no_conflict_is_an_empty_section_with_a_note():
    eng = C.Contradictions(CFG, nli=False)
    res = eng.run("How much did Sweden install?", [chunk("A#1", "Sweden installed 1.9 GW of onshore wind in 2022."),
                                                    chunk("B#1", "Sweden installed 1.9 GW of onshore wind in 2022.")], DOCS)
    assert res["findings"] == [] and "No conflicting" in res["note"]
    ans = C.fill_answer(Answer(question="q"), res, 0.5)
    assert ans.conflicting_evidence == [] and ans.trace["contradictions"]["note"]
    assert C.Contradictions(CFG, nli=False).run("q", [], {})["findings"] == []          # nothing at all: still no error


def test_unconfirmed_genuine_conflict_is_reported_as_uncertain():
    quiet = lambda pairs: [{"contradiction": 0.1, "entailment": 0.1, "neutral": 0.8}] * len(pairs)
    res = C.Contradictions(CFG, nli=quiet).run("Denmark offshore wind", NEW_CHUNKS[1::2], DOCS)
    assert res["findings"][0]["kind"] == "genuine" and any("does not see a contradiction" in u for u in res["uncertainty"])


def test_copies_and_unrelated_claims_are_not_paired():
    docs = dict(DOCS, B={"date": "2024-03-01", "duplicate_of": "A"})
    res = C.Contradictions(CFG, nli=False).run("Sweden onshore wind", NEW_CHUNKS[:1] + NEW_CHUNKS[2:3], docs)
    assert res["findings"] == [] and res["n_pairs"] == 0                                # B is a copy of A
    res = C.Contradictions(CFG, nli=False).run("Sweden onshore wind", NEW_CHUNKS, DOCS)
    assert all(f["a"]["subject"] == f["b"]["subject"] for f in res["findings"])         # Sweden is never paired with Denmark


def test_a_percentage_does_not_take_a_qualifier_from_the_total():
    c = claim("A#1", "Onshore wind made up 87% of the new installations with 16.7 GW.", "16.7 GW")
    assert c.qualifiers.get("segment") == ["onshore"]              # not taken by the nearer 87%


def test_genuine_with_an_undated_side_and_different_document_dates_is_caveated():
    res = C.Contradictions(CFG, nli=False).run("How much did Spain install?", [chunk("A#1", "Spain installed 12 GW of wind."),
                                                                            chunk("B#1", "Spain installed 14 GW of wind.")], DOCS)
    f = res["findings"][0]
    assert f["kind"] == "genuine" and "not excluded" in f["caveats"][0] and any("not excluded" in u for u in res["uncertainty"])
