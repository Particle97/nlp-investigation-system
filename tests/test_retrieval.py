"""T05 retrieval tests: toy data, CPU, seconds. The embedder is a deterministic fake (hashed bag of words): no model is loaded."""
import copy
import math
import zlib

import numpy as np
import pytest

from nlpinv.ingest import build as build_mod
from nlpinv.ingest.store import Store
from nlpinv.retrieval import index as index_mod
from nlpinv.retrieval.base import Corpus, Filters, year_of
from nlpinv.retrieval.bm25 import BM25, BM25Retriever, tokenize
from nlpinv.retrieval.dense import DenseRetriever
from nlpinv.retrieval.graph import GraphRetriever


@pytest.fixture(scope="module")
def base_cfg():
    return build_mod.load_config("config.yaml")


@pytest.fixture
def cfg(base_cfg):
    return copy.deepcopy(base_cfg)


class FakeEmbed:
    """Hashed bag of words, L2-normalised. Counts the texts it was asked to embed."""
    def __init__(self, dim=64):
        self.dim, self.calls = dim, 0

    def __call__(self, texts):
        self.calls += len(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, zlib.crc32(w.encode()) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


def chunk(cid, text, period=None, entities=(), relations=(), meta=None):
    doc = cid.split("#")[0]
    return {"type": "chunk", "chunk_id": cid, "doc_id": doc, "text": text, "section": "", "period": period,
            "entities": list(entities), "relations": list(relations), "meta": meta or {}}


def doc(did, fmt="pdf", date=None, dup=None, near=None, columns=None):
    meta = {}
    if near:
        meta["near_duplicate_of"] = near
    if columns:
        meta["columns"] = columns
    return {"doc_id": did, "fmt": fmt, "date": date, "doc_type": "market_report", "duplicate_of": dup, "meta": meta}


def ent(text, label, norm=None):
    return {"text": text, "label": label, "norm": norm or text}


def toy(cfg, include_duplicates=False):
    docs = {d["doc_id"]: d for d in [doc("A", date="2023-08"), doc("B", date="2024"), doc("C", date=None),
                                     doc("A2", dup="A", date="2023-08"), doc("N", near="A", date="2023")]}
    rows = [
        chunk("A#0", "Hornsea Two is an offshore wind farm operated by Orsted in the United Kingdom", "2023",
              [ent("Hornsea Two", "PROJECT", "Hornsea 2"), ent("Orsted", "ORG"), ent("United Kingdom", "GPE")],
              [{"head": "Orsted", "rel": "operates", "tail": "Hornsea 2"}]),
        chunk("A#1", "The grid connection needs new cable capacity", None),
        chunk("B#0", "Solar capacity grew strongly while offshore wind additions slowed", "2022"),
        chunk("B#1", "Offshore wind pipeline in the US reached record levels", None,
              [ent("US", "GPE", "United States")]),
        chunk("C#0", "Undated memo about wind turbines and cable costs", None),
        chunk("A2#0", "Hornsea Two is an offshore wind farm operated by Orsted in the United Kingdom", "2023"),
        chunk("N#0", "Excerpt: offshore wind pipeline record levels", "2023"),
    ]
    return Corpus(rows, docs, cfg, include_duplicates)


# ---------- tokenizer and BM25 maths ----------
def test_tokenize_folds_numbers_and_stopwords():
    stop = {"the", "and"}
    assert tokenize("The Ørsted farm: 4,885 MW, 1.5 GW and Hornsea-2!", stop) == ["orsted", "farm", "4,885", "mw", "1.5", "gw", "hornsea", "2"]
    assert "the" not in tokenize("the wind", stop) and "the" in tokenize("the wind")


def test_bm25_score_matches_hand_computation():
    bm = BM25(k1=1.5, b=0.75)
    bm.add(["d1", "d2", "d3"], ["wind turbine wind farm", "solar farm", "grid cable"])
    N, n, tf, dl, avgdl = 3, 1, 2, 4, 8 / 3
    idf = math.log(1 + (N - n + 0.5) / (n + 0.5))
    expected = idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl))
    s = bm.score("wind")
    assert s[0] == pytest.approx(expected) and s[1] == 0 and s[2] == 0
    assert bm.idf("wind") == pytest.approx(idf) and bm.idf("nonexistent") == pytest.approx(math.log(1 + 3.5 / 0.5))


def test_bm25_saturation_and_length_normalisation():
    bm = BM25(k1=1.5, b=0.75)
    bm.add(["one", "many", "long"], ["wind a", "wind wind wind wind wind a", "wind " + "filler " * 40])
    s = bm.score("wind")
    assert s[1] > s[0]                              # more occurrences score higher...
    assert s[1] < s[0] * 5                          # ...but saturate: 5x the tf is far from 5x the score
    assert s[0] > s[2]                              # the same single occurrence in a much longer chunk scores lower
    flat = BM25(k1=1.5, b=0.0)
    flat.add(["one", "long"], ["wind a", "wind " + "filler " * 40])
    assert flat.score("wind")[0] == pytest.approx(flat.score("wind")[1])   # b=0: no length normalisation


def test_bm25_incremental_equals_fresh_build():
    texts = {"a": "offshore wind farm", "b": "solar farm output", "c": "grid cable offshore", "d": "wind wind wind",
             "e": "something else"}
    fresh = BM25()
    fresh.add(["a", "c", "d", "x"], [texts["a"], texts["c"], texts["d"], "new chunk about wind"])
    inc = BM25()
    inc.add(["a", "b", "c", "e"], [texts["a"], texts["b"], texts["c"], texts["e"]])
    inc.remove(["b", "e"])
    inc.add(["d", "x"], [texts["d"], "new chunk about wind"])
    assert inc.n_dead == 2
    inc.compact()
    assert inc.n_dead == 0 and inc.n_live == 4
    assert dict(inc.search("offshore wind", 10)) == pytest.approx(dict(fresh.search("offshore wind", 10)))
    assert inc.idf("farm") == pytest.approx(fresh.idf("farm")) and inc.avgdl == pytest.approx(fresh.avgdl)
    inc.add(["a"], ["replaced text only about hydro"])  # re-adding an id replaces it
    assert [i for i, _ in inc.search("offshore", 10)] == ["c"] and [i for i, _ in inc.search("hydro", 10)] == ["a"]


def test_bm25_save_load_roundtrip(tmp_path):
    bm = BM25(stopwords={"the"})
    bm.add(["a", "b"], ["offshore wind farm", "solar farm"])
    bm.save(tmp_path / "bm.pkl", {"keys": {"a": "1"}})
    loaded, extra = BM25.load(tmp_path / "bm.pkl")
    assert loaded.search("farm", 5) == bm.search("farm", 5) and extra == {"keys": {"a": "1"}}
    assert BM25.load(tmp_path / "missing.pkl") is None


# ---------- corpus, duplicates, filters ----------
def test_duplicate_docs_skipped_but_near_duplicates_kept(cfg):
    c = toy(cfg)
    assert "A2#0" not in c.chunk_ids and "N#0" in c.chunk_ids and c.n_duplicate_chunks == 1
    assert "A2#0" in toy(cfg, include_duplicates=True).chunk_ids


def test_bm25_does_not_double_count_duplicates(cfg, tmp_path):
    r = BM25Retriever(toy(cfg), cfg, tmp_path)
    r.sync()
    hits = r.search("Hornsea Orsted", 5)
    assert [h.chunk_id for h in hits] == ["A#0"]


def test_filters_fmt_doc_ids_and_validation(cfg, tmp_path):
    docs = {"T": doc("T", "pdf"), "S": doc("S", "csv", date="2023")}
    rows = [chunk("T#0", "wind capacity text", "2023"), chunk("S#0", "wind capacity row", "2023")]
    c = Corpus(rows, docs, cfg)
    r = BM25Retriever(c, cfg, tmp_path)
    r.sync()
    assert {h.chunk_id for h in r.search("wind capacity", 5)} == {"T#0", "S#0"}
    assert [h.chunk_id for h in r.search("wind capacity", 5, {"exclude_fmt": ["csv"]})] == ["T#0"]
    assert [h.chunk_id for h in r.search("wind capacity", 5, {"doc_ids": ["S"]})] == ["S#0"]
    with pytest.raises(ValueError):
        r.search("wind", 5, {"periood": 2023})
    with pytest.raises(ValueError):
        Filters.parse({"period": "soon"})


# ---------- temporal ----------
def test_year_of():
    assert year_of("2023") == 2023 and year_of("2023-Q3") == 2023 and year_of("2024-08") == 2024 and year_of(None) == 0
    assert year_of("12345") == 0


def test_effective_period_resolution(cfg):
    c = toy(cfg)
    row = {cid: i for i, cid in enumerate(c.chunk_ids)}
    assert c.eff_year[row["A#0"]] == 2023 and c.eff_src[row["A#0"]] == 1     # chunk.period
    assert c.eff_year[row["A#1"]] == 2023 and c.eff_src[row["A#1"]] == 2     # doc.date fallback
    assert c.eff_year[row["B#0"]] == 2022 and c.eff_src[row["B#0"]] == 1     # chunk period wins over doc date 2024
    assert c.eff_src[row["C#0"]] == 0                                        # neither: dropped by restrict


def test_temporal_restrict(cfg, tmp_path):
    r = BM25Retriever(toy(cfg), cfg, tmp_path)
    r.sync()
    q = "wind cable capacity offshore"
    got = {h.chunk_id for h in r.search(q, 10, {"period": 2023, "period_mode": "restrict"})}
    assert got == {"A#0", "A#1", "N#0"}                                      # not B#0 (2022), B#1 (2024), C#0 (undated)
    assert "C#0" in {h.chunk_id for h in r.search(q, 10)}                    # no period filter: nothing is dropped
    assert {h.chunk_id for h in r.search(q, 10, {"period": "2022"})} == {"B#0"}
    assert r.search(q, 10, {"period": 2022})[0].chunk_id == "B#0"            # default mode is restrict


def test_temporal_boost_weights(cfg, tmp_path):
    cfg["retrieval"]["temporal"].update({"chunk_match_boost": 0.3, "doc_date_boost": 0.1})
    r = BM25Retriever(toy(cfg), cfg, tmp_path)
    r.sync()
    q = "wind cable capacity offshore"
    plain = {h.chunk_id: h.score for h in r.search(q, 10)}
    hits = r.search(q, 10, {"period": 2023, "period_mode": "boost"})
    assert {h.chunk_id for h in hits} == set(plain)                          # boost keeps every chunk, including undated C#0
    top = max(plain.values())
    by = {h.chunk_id: h.score for h in hits}
    assert by["A#0"] == pytest.approx(plain["A#0"] / top + 0.3)              # explicit chunk.period match
    assert by["A#1"] == pytest.approx(plain["A#1"] / top + 0.1)              # doc.date fallback match
    assert by["B#0"] == pytest.approx(plain["B#0"] / top)                    # other year: no boost
    assert by["C#0"] == pytest.approx(plain["C#0"] / top)                    # no period at all: kept, not boosted


# ---------- dense ----------
def test_dense_flat_and_hnsw_find_the_same_chunk(cfg, tmp_path):
    c = toy(cfg)
    out = {}
    for t in ("flat", "hnsw"):
        d = DenseRetriever(c, cfg, tmp_path / t, FakeEmbed(), index_type=t)
        d.sync()
        out[t] = [h.chunk_id for h in d.search("offshore wind pipeline record levels", 3)]
    assert out["flat"][0] in ("N#0", "B#1") and out["flat"] == out["hnsw"]


def test_dense_embeds_only_new_or_edited_chunks(cfg, tmp_path):
    emb = FakeEmbed()
    c = toy(cfg)
    DenseRetriever(c, cfg, tmp_path, emb).sync()
    assert emb.calls == len(c)
    n0 = emb.calls
    DenseRetriever(toy(cfg), cfg, tmp_path, emb).sync()
    assert emb.calls == n0                                                    # nothing changed: nothing embedded
    docs = {d: c.docs[d] for d in c.docs}
    rows = [dict(r) for r in c.raw]
    rows[2] = dict(rows[2], text="Solar capacity and hydro grew")             # edit one chunk
    rows.append(chunk("B#9", "brand new chunk about storage", "2024"))
    d = DenseRetriever(Corpus(rows, docs, cfg), cfg, tmp_path, emb)
    stats = d.sync()
    assert emb.calls == n0 + 2 and stats["embedded"] == 2 and stats["reused"] == len(c) - 1
    assert d.search("brand new storage", 1)[0].chunk_id == "B#9"


def test_dense_filters_and_restrict(cfg, tmp_path):
    for t in ("flat", "hnsw"):
        d = DenseRetriever(toy(cfg), cfg, tmp_path / t, FakeEmbed(), index_type=t)
        d.sync()
        got = d.search("wind", 10, {"period": 2023})
        assert {h.chunk_id for h in got} == {"A#0", "A#1", "N#0"}
        assert [h.chunk_id for h in d.search("wind", 10, {"doc_ids": ["B"], "period": 2024})] == ["B#1"]
        assert d.search("wind", 10, {"doc_ids": ["nope"]}) == []


# ---------- graph ----------
def graph(cfg, rows=None, docs=None):
    c = toy(cfg) if rows is None else Corpus(rows, docs, cfg)
    g = GraphRetriever(c, cfg)
    g.sync()
    return g


def test_graph_links_aliases_and_joins_on_norm(cfg):
    g = graph(cfg)
    assert g.link_entities("How big is the offshore pipeline in the USA?") == ["United States"]  # alias; B#1 text says "US"
    assert g.link_entities("What does Orsted operate? Hornsea Project Two?") == ["Orsted", "Hornsea 2"]
    assert g.link_entities("Who does \u00d8rsted work with?") == ["Orsted"]       # non-ASCII spelling must not split the word
    assert g.link_entities("tell us about wind") == []                         # lowercase 'us' is the pronoun, not the country
    assert g.link_entities("the US pipeline") == ["United States"]
    hits = g.search("pipeline in the USA", 3)
    assert hits[0].chunk_id == "B#1" and hits[0].retriever == "graph"


def test_graph_relation_cue_and_neighbours(cfg):
    g = graph(cfg)
    assert g.asked_relations("Who operates Hornsea Two?") == {"operates"}
    hits = [h.chunk_id for h in g.search("Who operates Hornsea Two?", 5)]
    assert hits[0] == "A#0" and "A2#0" not in hits                             # duplicate doc never returned
    assert g.explain("Who operates Hornsea Two?")["neighbours"]["Hornsea 2"] == {"Orsted": ["operates"]}
    hits_orsted = [h.chunk_id for h in g.search("Orsted", 5)]
    assert hits_orsted == ["A#0"]
    assert g.search("no entities here", 5) == []


def test_graph_other_relation_type_does_not_add_neighbours(cfg):
    g = graph(cfg)
    s_operates = g.score("Who operates Hornsea Two?")
    s_owns = g.score("Who owns Hornsea Two?")                                  # edge is 'operates': no relation bonus, no neighbour
    row = g.corpus.id2row["A#0"]
    assert s_operates[row] > s_owns[row]


def test_graph_csv_entities_via_entities_of_and_tabular_weight(cfg):
    docs = {"T": doc("T", "pdf", date="2023"), "S": doc("S", "csv", date="2023", columns=["Area", "Year"])}
    rows = [chunk("T#0", "Germany expanded offshore wind", "2023", [ent("Germany", "GPE")]),
            chunk("S#0", "Area: Germany; Year: 2023; Capacity (GW): 9", "2023", meta={"group": "Area=Germany"})]
    g = graph(cfg, rows, docs)
    assert g.link_entities("offshore wind in Germany") == ["Germany"]
    hits = g.search("Germany", 5)
    assert [h.chunk_id for h in hits] == ["T#0", "S#0"]                        # CSV row found via entities_of, ranked below the text chunk
    assert hits[1].score == pytest.approx(hits[0].score * cfg["retrieval"]["graph"]["tabular_weight"])
    assert [h.chunk_id for h in g.search("Germany", 5, {"exclude_fmt": ["csv"]})] == ["T#0"]


def test_graph_hops_reach_two_steps(cfg):
    cfg["retrieval"]["graph"]["hops"] = 2
    docs = {"T": doc("T", date="2023")}
    rows = [chunk("T#0", "Alpha owns Beta", "2023", [ent("Alpha", "ORG"), ent("Beta", "PROJECT")],
                  [{"head": "Alpha", "rel": "owns", "tail": "Beta"}]),
            chunk("T#1", "Beta is located in Gamma", "2023", [ent("Beta", "PROJECT"), ent("Gamma", "GPE")],
                  [{"head": "Beta", "rel": "located_in", "tail": "Gamma"}]),
            chunk("T#2", "Gamma has a grid", "2023", [ent("Gamma", "GPE")])]
    g = graph(cfg, rows, docs)
    assert "T#2" in [h.chunk_id for h in g.search("What does Alpha own?", 5)]   # Alpha -> Beta -> Gamma
    cfg["retrieval"]["graph"]["hops"] = 1
    g1 = graph(cfg, rows, docs)
    assert "T#2" not in [h.chunk_id for h in g1.search("What does Alpha own?", 5)]


# ---------- sync against a store ----------
def test_sync_picks_up_a_changed_duplicate_flag(cfg, tmp_path):
    c = toy(cfg, include_duplicates=True)
    store = Store(tmp_path / "store.jsonl")
    by_doc = {}
    for r in c.raw:
        by_doc.setdefault(r["doc_id"], []).append(r)
    for d, rs in by_doc.items():
        store.entries[d] = {"doc": {"type": "doc", "file": d, **c.docs[d]}, "chunks": rs}
    emb = FakeEmbed()
    rs = index_mod.sync_indexes(store, cfg, tmp_path, emb)
    assert "A2#0" not in rs["bm25"].ids and "A2#0" not in rs["dense"].ids and "A2#0" not in rs["graph"].ids
    n_embedded = emb.calls
    store.entries["A2"]["doc"]["duplicate_of"] = None                          # dedup changed, no chunk added or removed
    rs = index_mod.sync_indexes(store, cfg, tmp_path, emb)
    assert "A2#0" in rs["bm25"].ids and "A2#0" in rs["dense"].ids and emb.calls == n_embedded + 1
    store.entries["A2"]["doc"]["duplicate_of"] = "A"
    rs = index_mod.sync_indexes(store, cfg, tmp_path, emb)
    assert "A2#0" not in rs["bm25"].ids and "A2#0" not in rs["dense"].ids and emb.calls == n_embedded + 1
    assert [h.chunk_id for h in rs["bm25"].search("Hornsea", 5)] == ["A#0"]


def test_graph_drops_common_words_tagged_as_entities(cfg):
    docs = {"T": doc("T", date="2023")}
    rows = [chunk("T#0", "Capacity table. Orsted built the farm.", "2023", [ent("Capacity", "ORG"), ent("Orsted", "ORG")])]
    rows += [chunk(f"T#{i}", "the installed capacity grew and capacity targets rose", "2023") for i in range(1, 7)]
    g = graph(cfg, rows, docs)
    assert "Capacity" in g.generic and "Capacity" not in g.ent_rows           # 1 capitalised vs 12 lower-case occurrences
    assert "Orsted" in g.ent_rows and g.link_entities("installed capacity targets") == []
    assert g.search("Orsted", 3)[0].chunk_id == "T#0"


def test_graph_generic_rule_title_case_words_urls_and_table_words(cfg):
    """T06: an ordinary word kept capitalised by headings is still generic; URLs are not lower-case uses of a name; a table
    category that is also an ordinary word links only when the query capitalises it; phrases keep the looser bar."""
    docs = {"T": doc("T", date="2023"), "S": doc("S", "csv", date="2023", columns=["Area", "Year"])}
    rows = [chunk("T#0", "Marine Spatial Planning. National Grid. Orsted builds Seagreen Wind Farm", "2023",
                  [ent("National", "ORG"), ent("Orsted", "ORG"), ent("Seagreen Wind Farm", "PROJECT")]),
            chunk("S#0", "Area: Marine; Year: 2023; Capacity: 1", "2023", meta={"group": "Area=Marine"})]  # table-derived node
    # 'National': 7 capitalised (headings), 3 lower-case uses -> 70% capitalised: generic under the word bar (0.75)
    rows += [chunk(f"T#{i}", "National Policy. National Targets. a national plan", "2023") for i in range(1, 4)]
    rows += [chunk("T#4", "National Report. marine habitats, marine life and marine birds. See orsted.com and www.orsted.com/x", "2023"),
             chunk("T#5", "Marine Strategy. Marine Areas. Marine Protected. Marine Life. Marine Birds. Marine Sites", "2023"),
             chunk("T#6", "seagreen wind farm notes", "2023")]
    g = graph(cfg, rows, docs)
    assert "National" in g.generic and "Orsted" not in g.generic          # orsted.com does not count as lower case
    assert "Seagreen Wind Farm" not in g.generic                           # phrase: 1 of 2 capitalised, looser bar 0.5 holds
    assert "Marine" in g.case_sensitive and "Marine" not in g.generic      # table node: kept, but case-sensitive
    assert g.link_entities("effects on the marine environment") == []
    assert g.link_entities("Marine energy capacity") == ["Marine"]
    cfg["retrieval"]["graph"]["min_case_ratio_word"] = 0.5               # old bar: 70% capitalised is not generic
    g2 = graph(cfg, rows, docs)
    assert "National" not in g2.generic and g2.link_entities("the marine environment") == ["Marine"]


def test_config_stopword_list_is_all_strings(base_cfg):
    sw = base_cfg["retrieval"]["bm25"]["stopword_list"]
    assert sw and all(isinstance(w, str) for w in sw)          # YAML reads a bare on / no as booleans: they must be quoted
    assert {"on", "no", "the"} <= set(sw) and len(set(sw)) == len(sw)
    assert BM25Retriever._stopwords(base_cfg) == frozenset(sw)


def test_stopword_change_rebuilds_the_bm25_index(cfg, tmp_path):
    r = BM25Retriever(toy(cfg), cfg, tmp_path)
    r.sync()
    assert r.search("the grid", 5) and r.bm25.stopwords == frozenset(cfg["retrieval"]["bm25"]["stopword_list"])
    cfg["retrieval"]["bm25"]["stopword_list"] = ["grid"]
    r2 = BM25Retriever(toy(cfg), cfg, tmp_path)
    assert r2.sync()["added"] == len(r2.corpus)                # saved index had another stopword set: rebuilt from scratch
    assert r2.search("grid", 5) == []                          # 'grid' is now a stopword


def test_hop_decay_and_checkpoint_size_come_from_config(cfg, tmp_path):
    docs = {"T": doc("T", date="2023")}
    rows = [chunk("T#0", "Alpha owns Beta", "2023", [ent("Alpha", "ORG"), ent("Beta", "PROJECT")],
                  [{"head": "Alpha", "rel": "owns", "tail": "Beta"}]),
            chunk("T#1", "Beta is located in Gamma", "2023", [ent("Beta", "PROJECT"), ent("Gamma", "GPE")],
                  [{"head": "Beta", "rel": "located_in", "tail": "Gamma"}]),
            chunk("T#2", "Gamma has a grid", "2023", [ent("Gamma", "GPE")])]
    cfg["retrieval"]["graph"].update({"hops": 2, "neighbour_weight": 1.0, "hop_decay": 0.5})
    s_half = graph(cfg, rows, docs).score("What does Alpha own?")[2]
    cfg["retrieval"]["graph"]["hop_decay"] = 0.25
    s_quarter = graph(cfg, rows, docs).score("What does Alpha own?")[2]
    assert s_half > 0 and s_quarter == pytest.approx(s_half / 2)       # chunk T#2 is reached at hop 2 only
    cfg["retrieval"]["embed_checkpoint_chunks"] = 3
    emb = FakeEmbed()
    batches = []
    DenseRetriever(toy(cfg), cfg, tmp_path, lambda t: (batches.append(len(t)), emb(t))[1]).sync()
    assert batches == [3, 3] and sum(batches) == len(toy(cfg))        # 6 chunks in blocks of 3


# ---------- ingest.build wiring ----------
def _raw(tmp_path, files):
    d = tmp_path / "raw"
    d.mkdir(exist_ok=True)
    for name, text in files.items():
        (d / name).write_text(text, encoding="utf-8")
    return d


def _build_cfg(base_cfg, tmp_path, raw):
    c = copy.deepcopy(base_cfg)
    c["paths"] = {"raw": str(raw), "index": str(tmp_path / "index"), "sources": str(tmp_path / "none.csv")}
    c["chunking"] = {"size_tokens": 64, "overlap_tokens": 8, "require_exact_tokenizer": False}
    c["models"]["embedding"] = "definitely/not-a-real-model"          # offline tokenizer fallback, nothing is downloaded
    return c


def test_build_indexes_flag_syncs_retrieval_incrementally(base_cfg, tmp_path, monkeypatch):
    calls = []

    def fake_embed(texts, name, batch_size=64, normalize=True):
        calls.append(len(texts))
        return FakeEmbed()(texts)

    monkeypatch.setattr("nlpinv.models.embed", fake_embed)
    raw = _raw(tmp_path, {"A.txt": "Hornsea Two is an offshore wind farm in 2023.\n\nOrsted operates it.\n",
                          "B.txt": "Solar capacity grew in 2024 across the grid.\n"})
    c = _build_cfg(base_cfg, tmp_path, raw)
    idx = tmp_path / "index"

    build_mod.build(c, enrich=False)                                   # default: indexes=False -> parse only
    assert (idx / "store.jsonl").exists() and not (idx / "bm25.pkl").exists() and not calls

    c["retrieval"]["build_indexes"] = False
    build_mod.build(c, enrich=False, indexes=True, force=True)         # config switch off wins over the argument
    assert not (idx / "bm25.pkl").exists() and not calls

    c["retrieval"]["build_indexes"] = True
    r = build_mod.build(c, enrich=False, indexes=True)
    n_chunks = r["chunks"]
    assert (idx / "bm25.pkl").exists() and (idx / "dense" / "emb.npy").exists() and sum(calls) == n_chunks
    rs = index_mod.load_retrievers(c, embed_fn=FakeEmbed())
    assert rs["bm25"].search("Hornsea offshore", 3)[0].chunk_id.startswith("A#")

    calls.clear()
    build_mod.build(c, enrich=False, indexes=True)                     # nothing changed: nothing embedded
    assert calls == []

    (raw / "C.txt").write_text("Cable costs rose sharply in 2022.\n", encoding="utf-8")   # add one document
    r2 = build_mod.build(c, enrich=False, indexes=True)
    assert r2["new"] == 1 and sum(calls) == r2["chunks"] - n_chunks    # only the new document's chunks are embedded
    assert any(h.chunk_id.startswith("C#") for h in index_mod.load_retrievers(c, embed_fn=FakeEmbed())["bm25"].search("cable", 3))
