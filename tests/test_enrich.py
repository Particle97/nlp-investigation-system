"""T04 enrichment tests: toy data, CPU, seconds. No transformer is loaded: model calls are replaced by fakes."""
import copy
import json
import random

import numpy as np
import pytest

from nlpinv.enrich import classify, dedup, ner, pipeline, relations
from nlpinv.ingest import build as build_mod
from nlpinv.ingest.store import Store


@pytest.fixture(scope="module")
def cfg():
    return build_mod.load_config("config.yaml")


def ent(text, label, full, cfg, **kw):
    i = full.index(text)
    return {"text": text, "label": label, "start": i, "end": i + len(text), "norm": ner.canonical(text, label, cfg), **kw}


# ---------- NER rules ----------
def test_quantities_are_normalised_to_base_units(cfg):
    t = "Hornsea Two (1,386 MW), the 132-megawatt South Fork, 3.8 GW, 52,687 megawatts and 2.5 terawatt hours."
    q = {e["text"]: e for e in ner.rule_entities(t, cfg) if e["label"] == "QUANTITY"}
    assert q["1,386 MW"]["value"] == 1386 and q["1,386 MW"]["norm_unit"] == "MW"
    assert q["132-megawatt"]["unit"] == "MW" and q["132-megawatt"]["norm_value"] == 132
    assert q["3.8 GW"]["norm_value"] == 3800 and q["3.8 GW"]["unit"] == "GW" and q["3.8 GW"]["norm_unit"] == "MW"
    assert q["52,687 megawatts"]["norm_value"] == 52687
    assert q["2.5 terawatt hours"]["norm_unit"] == "MWh" and q["2.5 terawatt hours"]["norm_value"] == 2.5e6
    s2 = {e["text"]: e for e in ner.rule_entities("Asia Capacity 2 382 GW and 1\u00a0961 GW but in 2023 382 GW.", cfg) if e["label"] == "QUANTITY"}
    assert s2["2 382 GW"]["value"] == 2382 and s2["1\u00a0961 GW"]["norm_value"] == 1961000 and s2["382 GW"]["value"] == 382
    assert q["3.8 GW"]["norm"] == "3800 MW"  # human-readable, no exponent


def test_percent_and_date_rules(cfg):
    t = "Share rose 1.8% and 8.1 percent in August 2023, on 14 April 2022, in Q3 2015 and in 2024; not 2,024 or 1.2024."
    es = ner.rule_entities(t, cfg)
    assert {e["norm"] for e in es if e["label"] == "PERCENT"} == {"1.8%", "8.1%"}
    assert {e["norm"] for e in es if e["label"] == "DATE"} == {"2023-08", "2022-04-14", "2015-Q3", "2024"}


def test_aliases_diacritics_and_project_gazetteer(cfg):
    assert ner.canonical("Ørsted", "ORG", cfg) == "Orsted" == ner.canonical("Orsted", "ORG", cfg)
    assert {ner.canonical(x, "GPE", cfg) for x in ("U. S.", "U.S.", "United States", "USA")} == {"United States"}
    t = "Hornsea Project Two Offshore Wind Farm, Hornsea Two and Hornsea 2 are one project; Hornsea 3 is another."
    norms = [e["norm"] for e in ner.rule_entities(t, cfg) if e["label"] == "PROJECT"]
    assert norms == ["Hornsea 2", "Hornsea 2", "Hornsea 2", "Hornsea 3"]
    # generic words are not projects
    assert not [e for e in ner.rule_entities("Offshore Wind Market Report and Floating Offshore Wind.", cfg)
                if e["label"] == "PROJECT"]


def test_postprocess_snaps_words_drops_noise_and_overrides_only_overlaps(cfg):
    t = "Ørsted’s Hornsea 2 wind farm lies off the coast of Yorkshire, per the EU and O&M data."
    sp = lambda s, lab, score, a=0, b=0: {"entity_group": lab, "score": score, "start": t.index(s) + a, "end": t.index(s) + len(s) + b}
    spans = [sp("Ørsted", "ORG", 0.99, 1, -1),             # fragment 'rste' -> snapped to the whole word
             sp("Hornsea", "LOC", 0.99),                         # overlaps the PROJECT rule span -> removed
             sp("Yorkshire", "LOC", 0.95),                       # kept, LOC -> GPE
             sp("EU", "ORG", 0.5),                               # below min_score
             sp("EU", "MISC", 0.99),                             # MISC dropped
             sp("O&M", "ORG", 0.99),                             # stop entity
             {"entity_group": "ORG", "score": 0.98, "start": 0, "end": 1}]   # second span on the same word: kept once
    out = ner.postprocess(t, spans, cfg)
    got = {(e["text"], e["label"]) for e in out}
    assert ("Ørsted", "ORG") in got and ("Hornsea 2", "PROJECT") in got and ("Yorkshire", "GPE") in got
    assert not [e for e in out if e["text"] in ("Hornsea", "EU", "O&M", "rste")]
    orsted = next(e for e in out if e["label"] == "ORG")
    assert orsted["norm"] == "Orsted" and t[orsted["start"]:orsted["end"]] == "Ørsted"  # possessive 's trimmed
    assert next(e for e in out if e["label"] == "GPE")["norm"] == "Yorkshire"
    assert len([e for e in out if e["label"] == "ORG"]) == 1


def test_csv_entities_come_from_metadata_not_the_store(cfg):
    doc = {"fmt": "csv", "meta": {"columns": ["entity", "code", "year"]}}
    c = {"meta": {"group": "entity=Germany"}, "period": "2020", "entities": []}
    assert [(e["label"], e["norm"]) for e in ner.entities_of(c, doc, cfg)] == [("GPE", "Germany"), ("DATE", "2020")]
    tech = {"fmt": "csv", "meta": {"columns": ["entity", "year", "capacity"]}}
    assert ner.entities_of({"meta": {"group": "entity=Wind (total)"}}, tech, cfg)[0]["label"] == "TECHNOLOGY"
    area = {"fmt": "csv", "meta": {}}
    assert ner.entities_of({"meta": {"group": "Area=ASEAN"}}, area, cfg)[0] == {"text": "ASEAN", "label": "GPE", "norm": "ASEAN"}
    assert ner.entities_of({"meta": {"group": ""}}, area, cfg) == []
    text_doc = {"fmt": "pdf"}
    assert ner.entities_of({"entities": [{"text": "X", "label": "ORG"}], "meta": {}}, text_doc, cfg) == [{"text": "X", "label": "ORG"}]


# ---------- relations (needs the spaCy model for the parse) ----------
@pytest.fixture(scope="module")
def nlp(cfg):
    spacy = pytest.importorskip("spacy")
    try:
        return spacy.load(cfg["models"]["spacy"], disable=["ner"])
    except OSError:
        pytest.skip("spaCy model not installed (python -m spacy download en_core_web_sm)")


def rels(nlp, cfg, text, org=(), gpe=()):
    ents = ner.rule_entities(text, cfg)
    ents += [ent(s, "ORG", text, cfg) for s in org] + [ent(s, "GPE", text, cfg) for s in gpe]
    ents.sort(key=lambda e: e["start"])
    return {(r["head"], r["rel"], r["tail"]) for r in relations.extract_relations(nlp(text), ents, cfg)}


def test_dependency_relations_active_passive_participle_and_conjunction(nlp, cfg):
    assert ("Orsted", "operates", "Hornsea 2") in rels(nlp, cfg, "Orsted operates Hornsea Project Two Offshore Wind Farm.", ["Orsted"])
    assert ("Orsted", "operates", "Hornsea 2") in rels(nlp, cfg, "Hornsea 2 is operated by Orsted.", ["Orsted"])
    r = rels(nlp, cfg, "New England Wind (owned by Avangrid) and SouthCoast Wind (owned by EDPR) asked regulators to leave.",
             ["Avangrid", "EDPR"])
    assert ("Avangrid", "owns", "New England Wind") in r and ("EDPR", "owns", "SouthCoast Wind") in r
    assert ("Avangrid", "owns", "SouthCoast Wind") not in r  # coordinated project must not inherit the owner
    r = rels(nlp, cfg, "Developers Orsted and Eversource started building monopiles at the Revolution Wind project.",
             ["Orsted", "Eversource"])
    assert {("Orsted", "develops", "Revolution Wind"), ("Eversource", "develops", "Revolution Wind")} <= r


def test_regex_relations_location_capacity_and_exclusions(nlp, cfg):
    r = rels(nlp, cfg, "The 132-megawatt South Fork Wind Farm lies off Rhode Island; Vineyard Wind 1 (800 MW) is in Massachusetts.",
             gpe=["Rhode Island", "Massachusetts"])
    assert {("South Fork Wind", "capacity", "132 MW"), ("South Fork Wind", "located_in", "Rhode Island"),
            ("Vineyard Wind 1", "capacity", "800 MW")} <= r
    # known limitation (measured system, see relations_dev.json): a quantity between project and place blocks located_in
    assert ("Vineyard Wind 1", "located_in", "Massachusetts") not in r
    # each quantity belongs to one head only
    r = rels(nlp, cfg, "South Fork Wind (132 MW) and Vineyard Wind 1 (800 MW) are on track.")
    assert ("Vineyard Wind 1", "capacity", "132 MW") not in r and ("South Fork Wind", "capacity", "132 MW") in r
    # a country's capacity needs the word 'capacity'; additions are not capacity
    assert ("United Kingdom", "capacity", "14700 MW") in rels(nlp, cfg, "UK installed capacity reached 14.7 GW in 2023.", gpe=["UK"])
    assert not rels(nlp, cfg, "Ukraine installed 146 MW of new capacity.", gpe=["Ukraine"])
    assert not rels(nlp, cfg, "Oceania's installed capacity increased by 5.5 GW.", gpe=["Oceania"])
    # a place named after the project must not take the project's capacity
    r = rels(nlp, cfg, "Hornsea 2 wind farm is located 89km from the Yorkshire coast and has a capacity of 1320MW.", gpe=["Yorkshire"])
    assert ("Hornsea 2", "capacity", "1320 MW") in r and ("Yorkshire", "capacity", "1320 MW") not in r
    assert not rels(nlp, cfg, "Hornsea 2 was delayed while Germany's installed capacity reached 5 GW.", gpe=["Germany"])
    # table rows are skipped (neighbouring numbers cannot be attributed)
    assert not rels(nlp, cfg, "Status 2023 Total 42 MW 132 MW 174 MW 12 MW 3 MW Revolution Wind 2024 Notes 7 8 9.")
    # 'Offshore' in a title is not a locative; connected_to needs 'connected/linked to|with'
    assert not [x for x in rels(nlp, cfg, "South Fork Wind Delivers First Offshore Wind Power to Long Island.", gpe=["Long Island"])
                if x[1] == "located_in"]
    assert ("Revolution Wind", "connected_to", "Rhode Island") in rels(nlp, cfg, "Revolution Wind is connected to Rhode Island.", gpe=["Rhode Island"])


def test_relations_only_use_the_fixed_vocabulary(nlp, cfg):
    vocab = set(cfg["enrich"]["relations"]["vocabulary"])
    r = rels(nlp, cfg, "Orsted operates Hornsea 2 (1,386 MW) off Yorkshire.", ["Orsted"], ["Yorkshire"])
    assert r and {x[1] for x in r} <= vocab


# ---------- dedup ----------
def words(seed, n, vocab=700):
    rnd = random.Random(seed)
    return [f"w{rnd.randrange(vocab)}x{rnd.randrange(vocab)}" for _ in range(n)]


def entry(doc_id, ws, fmt="pdf", sha=None, chunk_words=100):
    chunks = [{"text": " ".join(ws[i:i + chunk_words])} for i in range(0, len(ws), chunk_words)]
    return doc_id + ".pdf", {"doc": {"doc_id": doc_id, "fmt": fmt, "sha256": sha or doc_id, "duplicate_of": None, "meta": {}},
                             "chunks": chunks}


class FakeStore:
    def __init__(self, items):
        self.entries = dict(items)


DD = {"shingle_words": 3, "num_perm": 128, "lsh_jaccard": 0.05, "containment": 0.85, "min_shingles": 100, "fmts": ["pdf", "html", "txt"]}


def test_dedup_exact_copy_excerpt_edit_and_unrelated(tmp_path):
    big = words(1, 1200)
    edited = list(big)
    for i in range(0, len(edited), 60):  # ~1.7% of words changed
        edited[i] = "changed" + str(i)
    st = FakeStore([entry("D01", big), entry("D02", big, sha="other"), entry("D03", big[:400]),
                    entry("D04", edited + words(7, 30)),  # edited copy that is also slightly longer (more shingles) than D01
                    entry("D05", words(99, 1200))])
    changed = dedup.apply_to_store(st, DD, tmp_path)
    d = {e["doc"]["doc_id"]: e["doc"] for e in st.entries.values()}
    assert changed and d["D02"]["duplicate_of"] == "D01" and d["D01"]["duplicate_of"] is None  # exact copy -> lowest id
    assert d["D03"]["duplicate_of"] is None and d["D03"]["meta"]["near_duplicate_of"] == "D01"  # excerpt: flagged, not filtered
    assert d["D03"]["meta"]["near_duplicate_containment"] >= 0.99
    assert d["D04"]["duplicate_of"] is None and d["D04"]["meta"]["near_duplicate_of"] == "D01"  # edited copy: later id flagged
    assert "near_duplicate_of" not in d["D01"]["meta"]  # ... never the original, even though the copy has more shingles
    assert "near_duplicate_of" not in d["D05"]["meta"] and d["D05"]["duplicate_of"] is None
    assert "near_duplicate_of" not in d["D01"]["meta"]  # the bigger doc is never flagged against its excerpt
    assert not dedup.apply_to_store(st, DD, tmp_path)  # idempotent, second pass reads the signature cache
    assert list(tmp_path.glob("dedup_*.npz"))


def test_dedup_min_shingles_and_csv_and_stale_flags_are_recomputed(tmp_path):
    big = words(2, 1200)
    small = words(3, 40)  # below min_shingles: never an excerpt candidate
    st = FakeStore([entry("D01", big), entry("D02", big, sha="x"), entry("D03", small), entry("D04", small, sha="y"),
                    entry("D06", big[:300], fmt="csv"), entry("D07", words(5, 60))])
    dedup.apply_to_store(st, DD, tmp_path)
    d = {e["doc"]["doc_id"]: e["doc"] for e in st.entries.values()}
    assert d["D04"]["duplicate_of"] == "D03"  # exact copies are caught whatever their size
    assert "near_duplicate_of" not in d["D07"]["meta"]  # too small
    assert "near_duplicate_of" not in d["D06"]["meta"]  # csv: exact hash only
    del st.entries["D01.pdf"]  # the canonical doc disappears: its copy must be un-flagged
    dedup.apply_to_store(st, DD, tmp_path)
    assert next(e["doc"] for e in st.entries.values() if e["doc"]["doc_id"] == "D02")["duplicate_of"] is None


def test_minhash_containment_estimate_is_consistent_with_exact(tmp_path):
    a, b = dedup.shingle_hashes([" ".join(words(4, 500))], 3), dedup.shingle_hashes([" ".join(words(4, 500)[:250])], 3)
    assert dedup.containment(b, a) == 1.0 and 0.45 < dedup.containment(a, b) < 0.55
    m1, m2 = dedup.minhash_of(a, 128), dedup.minhash_of(b, 128)
    assert 0.35 < m1.jaccard(m2) < 0.65  # true Jaccard ~0.5


# ---------- classification (pure parts) ----------
def test_rule_baseline_uses_other_docs_same_fmt_publisher_then_fmt_then_majority():
    tr = [("pdf", "DOE", "market_report"), ("pdf", "DOE", "market_report"), ("pdf", "IRENA", "statistics"), ("csv", "X", "statistics")]
    assert classify.rule_predict("pdf", "DOE", tr, "statistics") == "market_report"
    assert classify.rule_predict("pdf", "NEW", tr, "summary") in ("market_report", "statistics")  # same fmt, tie -> alphabetical
    assert classify.rule_predict("html", "NEW", tr, "summary") == "summary"


def test_knn_centroid_seeds_and_leave_one_out_holds_out_exact_duplicates():
    labels = ["a", "b"]
    seeds = np.array([[1.0, 0.0], [0.0, 1.0]])
    X = np.array([[1, 0.1], [1, 0.12], [0.1, 1], [0.12, 1], [1, 0.1]], float)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    y = ["a", "a", "b", "b", "a"]
    # doc 0 looks like class a; train holds only class-b docs. seeds/centroid still know class a from its description,
    # kNN can only answer from the labelled docs it has.
    got = {m: classify.predict_label(X[0], labels, seeds, X[2:4], ["b", "b"], m) for m in ("seeds", "centroid", "knn")}
    assert got == {"seeds": "a", "centroid": "a", "knn": "b"}
    assert classify.predict_label(X[0], labels, seeds, X[1:2], ["a"], "knn") == "a"
    # doc 0 and doc 4 are exact duplicates (same group): with the group held out doc 0 can only use doc 1-3
    grp = ["g0", "g1", "g2", "g3", "g0"]
    p = classify.leave_one_out(["d0", "d1", "d2", "d3", "d4"], X, y, ["pdf"] * 5, ["P"] * 5, grp, labels, seeds)
    assert p["knn"][0] == "a" and p["knn"][2] == "b" and set(p) == set(classify.METHODS)
    s = classify.summarise(y, p, labels)
    assert 0 <= s["knn"]["accuracy"] <= 1 and s["knn"]["per_class"]["a"]["n"] == 3


# ---------- pipeline: cache keys, incremental behaviour ----------
def text_entries():
    ents = {}
    for did, fmt, texts in (("T1", "pdf", ["Orsted operates Hornsea 2.", "Plain chunk."]), ("C1", "csv", ["Area=X rows"])):
        ents[did + "." + fmt] = {"doc": {"doc_id": did, "fmt": fmt, "sha256": did, "duplicate_of": None, "meta": {}},
                                 "chunks": [{"chunk_id": f"{did}#{i}", "text": t, "entities": [], "relations": [], "meta": {}}
                                            for i, t in enumerate(texts)]}
    return ents


def test_enrichment_is_cached_by_chunk_text_id_version_and_rules(cfg, monkeypatch, tmp_path):
    c = copy.deepcopy(cfg)
    c["paths"]["index"] = str(tmp_path)
    store = FakeStore(text_entries().items())
    calls = []
    fake_ner = lambda texts: (calls.append(list(texts)), [[{"text": "Orsted", "label": "ORG", "start": 0, "end": 6}] for _ in texts])[1]
    fake_rel = lambda texts, ents: [[{"head": "a", "rel": "owns", "tail": "b"}] for _ in texts]
    run = lambda **kw: pipeline.enrich_store(store, c, {}, steps=("ner", "relations"), ner_fn=fake_ner, rel_fn=fake_rel, **kw)
    s1 = run()
    assert s1["chunks_enriched"] == 2 and s1["changed"] and len(calls) == 1  # csv chunk skipped
    t1 = store.entries["T1.pdf"]["chunks"]
    assert t1[0]["entities"] and t1[0]["relations"] and t1[0]["meta"]["enrich"]
    assert store.entries["C1.csv"]["chunks"][0]["entities"] == []  # never stored for csv chunks
    s2 = run()
    assert s2["chunks_enriched"] == 0 and s2["chunks_cached"] == 2 and not s2["changed"] and len(calls) == 1
    t1[1]["text"] = "Edited chunk."  # only that chunk is redone
    assert run()["chunks_enriched"] == 1 and calls[-1] == ["Edited chunk."]
    t1[1]["chunk_id"] = "T1#9"  # chunk id is part of the key
    assert run()["chunks_enriched"] == 1
    monkeypatch.setattr(pipeline, "ENRICH_VERSION", 99)
    assert run()["chunks_enriched"] == 2
    c["enrich"]["ner"]["min_score"] = 0.123  # NER rules/config change -> everything is redone
    assert run()["chunks_enriched"] == 2
    assert run(force=True)["chunks_enriched"] == 2


def test_classification_is_recomputed_only_when_inputs_change(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["paths"]["index"] = str(tmp_path)
    c["enrich"]["doc_labels"] = str(tmp_path / "labels.csv")
    (tmp_path / "labels.csv").write_text("doc_id,doc_type,note\nT1,summary,\n", encoding="utf-8")
    store = FakeStore(text_entries().items())
    calls = []

    def fake_classify(entries, sources, cfg_, only=None):
        calls.append(set(only))
        return {d: "statistics" for d in only}

    run = lambda: pipeline.enrich_store(store, c, {}, steps=("classify",), classify_fn=fake_classify)
    assert run()["docs_classified"] == 2 and store.entries["T1.pdf"]["doc"]["doc_type"] == "statistics"
    assert run()["docs_classified"] == 0 and len(calls) == 1
    (tmp_path / "labels.csv").write_text("doc_id,doc_type,note\nT1,regulatory,\n", encoding="utf-8")  # labels changed
    assert run()["docs_classified"] == 2
    store.entries["T1.pdf"]["chunks"][0]["text"] = "different"  # a doc's text changed (LOO depends on all docs)
    assert run()["docs_classified"] == 2


# ---------- store + build wiring ----------
def test_store_documents_ignores_keys_added_to_the_doc_line(tmp_path):
    p = tmp_path / "store.jsonl"
    doc = {"type": "doc", "file": "a.txt", "sha256": "s", "params": "p", "doc_id": "A", "source_path": "a.txt", "fmt": "txt",
           "title": "t", "date": None, "doc_type": "summary", "duplicate_of": None, "meta": {}, "some_future_key": 1}
    p.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    d = Store(p).documents()[0]
    assert d.doc_id == "A" and d.doc_type == "summary"


def test_build_runs_enrichment_only_when_enabled_and_saves_its_changes(cfg, monkeypatch, tmp_path):
    from tests.test_ingest import cfg as ingest_cfg, make_pdf  # noqa: F401  (toy corpus builder)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "D_notes.txt").write_text("First line title\n\nSecond paragraph about grid constraints in 2021.\n", encoding="utf-8")
    c = ingest_cfg(tmp_path, raw)
    assert build_mod.build(c)["enrich"] == {}  # no enrich section in the config -> stage skipped
    c["enrich"] = {"enabled": True}
    seen = []

    def fake(store, cfg_, sources, force=False):
        seen.append(force)
        for e in store.entries.values():
            e["doc"]["doc_type"] = "summary"
        return {"changed": True}

    monkeypatch.setattr("nlpinv.enrich.pipeline.enrich_store", fake)
    r = build_mod.build(c)
    assert r["skipped"] == 1 and seen == [False]
    assert Store(tmp_path / "index" / "store.jsonl").documents()[0].doc_type == "summary"  # saved though nothing was re-parsed
    build_mod.build(c, enrich=False)
    assert seen == [False]  # --no-enrich
