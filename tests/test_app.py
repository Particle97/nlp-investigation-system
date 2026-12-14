"""T12 app helpers on toy data (CPU, no models)."""
import json

import pytest
import yaml

from nlpinv import app_support as A
from nlpinv.schema import Answer, Claim, Hit


@pytest.fixture
def data(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "A_notes.txt").write_text("Offshore wind\n\nThe farm reached 1,386 MW in 2022.\n", encoding="utf-8")
    (tmp_path / "sources.csv").write_text("filename,doc_id,pub_date\nA_notes.txt,A,2023-01-01\n", encoding="utf-8")
    cfg = {"paths": {"raw": str(raw), "index": str(tmp_path / "index"), "sources": str(tmp_path / "sources.csv")},
           "chunking": {"size_tokens": 64, "overlap_tokens": 8},
           "models": {"embedding": "definitely/not-a-real-model"}}   # offline token-count fallback
    A.ingest(cfg, enrich=False, indexes=False)
    return tmp_path, cfg


def test_load_app_config_extends_and_overrides_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({"paths": {"raw": "r", "index": "i", "sources": "s"},
                                                        "retrieval": {"top_k": 3}}), encoding="utf-8")
    (tmp_path / "over.yaml").write_text(yaml.safe_dump({"extends": "base.yaml", "paths": {"index": "x"}}), encoding="utf-8")
    cfg = A.load_app_config("over.yaml")
    assert cfg == {"paths": {"raw": "r", "index": "x", "sources": "s"}, "retrieval": {"top_k": 3}}


def test_upload_in_sandbox_leaves_main_data_unchanged(data, monkeypatch):
    root, cfg = data
    before = A.hash_data(cfg)
    monkeypatch.chdir(root)
    yaml_path = A.make_sandbox(cfg, root / "sandbox")
    (root / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    sb = A.load_app_config(yaml_path)
    assert sb["paths"]["index"].endswith("sandbox/index") and sb["chunking"] == cfg["chunking"]
    path, status = A.save_upload("B_new.txt", b"Grid links\n\nA 2 GW link opened in 2024.\n", sb["paths"]["raw"])
    assert status == "new" and path.parent.as_posix().endswith("sandbox/raw")
    stats = A.ingest(sb, enrich=False, indexes=False)
    assert stats["new"] == 1 and stats["skipped"] == 1               # only the upload is processed
    assert stats["added_ids"] and all(c.split("#")[0] == "B" for c in stats["added_ids"])   # doc_id = file prefix
    cmp = A.compare_hashes(before, A.hash_data(cfg))
    assert cmp["unchanged"], cmp
    assert not A.compare_hashes(A.hash_data(cfg), A.hash_data(sb))["unchanged"]


def test_sandbox_refuses_inside_index_and_existing_dest(data):
    root, cfg = data
    with pytest.raises(SystemExit):
        A.make_sandbox(cfg, root / "index" / "sb")
    (root / "taken").mkdir()
    with pytest.raises(SystemExit):
        A.make_sandbox(cfg, root / "taken")


def test_save_upload_rules(tmp_path):
    assert A.save_upload("x.txt", b"a", tmp_path)[1] == "new"
    assert A.save_upload("x.txt", b"a", tmp_path)[1] == "unchanged"
    with pytest.raises(ValueError):
        A.save_upload("x.txt", b"b", tmp_path)                       # never overwrite a different file
    with pytest.raises(ValueError):
        A.save_upload("x.exe", b"a", tmp_path)
    p, _ = A.save_upload("../../y.txt", b"a", tmp_path)               # directory parts are dropped
    assert p.parent == tmp_path


def test_answer_view_keeps_five_sections_and_citations():
    ans = Answer(question="q", supported_facts=[Claim("f", ["A#0"], "supported", 0.9)],
                 conflicting_evidence=[{"kind": "genuine", "reason": "r", "nli": {"contradiction": 0.9},
                                        "claims": [Claim("a", ["A#0"]), Claim("b", ["B#1"])]}],
                 inferences=[Claim("i", ["C#2"], "inferred", 0.5)], missing_information=["m"], uncertainty="u")
    v = A.answer_view(ans)
    assert all(s in v for s in A.SECTIONS)
    assert v["Conflicting evidence"][0]["kind"] == "genuine"
    assert A.cited_ids(v) == ["A#0", "C#2", "B#1"]


def test_source_view_returns_chunk_text(data):
    root, cfg = data
    from nlpinv.ingest.store import Store
    from nlpinv.retrieval.base import Corpus
    corpus = Corpus.from_store(Store(root / "index" / "store.jsonl"), cfg)
    cid = corpus.ids[0] if hasattr(corpus, "ids") else next(iter(corpus.id2row))
    v = A.source_view(cid, corpus)
    assert not v["missing"] and "1,386 MW" in v["text"] and v["doc_id"] == "A"
    assert A.source_view("Z#9", corpus)["missing"]


def test_verifier_rows_and_entity_segments():
    trace = {"generation": {"rounds": [{"claims": [{"text": "t", "label": "supported", "sources": ["A#0"],
                                                    "entail": 0.91234, "numbers": {"items": []}}]}]}}
    rows = A.verifier_rows(trace)
    assert rows == [{"round": 1, "claim": "t", "label": "supported", "sources": "A#0", "entail": 0.912}]
    segs = A.entity_segments("Hornsea 2 has 1,386 MW.", [{"start": 0, "end": 9, "label": "PROJECT"},
                                                          {"start": 14, "end": 22, "label": "QUANTITY"},
                                                          {"start": 15, "end": 18, "label": "X"}])
    assert segs == [("Hornsea 2", "PROJECT"), (" has ", None), ("1,386 MW", "QUANTITY"), (".", None)]


def test_compare_strategies_runs_each_strategy():
    class G:
        def search(self, q, k):
            return [Hit("A#0", 1.0, "graph")]

    class R:
        retrievers = {"graph": G()}

        def search(self, q, k, strategy, trace):
            trace.setdefault("retrieval", []).append({"strategy": strategy, "intent": "exact", "weights": {"bm25": 1.0}})
            return [Hit("A#0" if strategy != "dense" else "B#1", 0.5, strategy)]

    out = A.compare_strategies(R(), "q", 3)
    assert set(out["results"]) == set(A.COMPARE)
    assert out["found_by"] == {"A#0": 4, "B#1": 1}
    assert out["plan"]["intent"] == "exact"
    json.dumps(out)


def test_app_sandbox_launcher_isolates_and_cleans_up(data, monkeypatch):
    from nlpinv import app_sandbox as S
    root, cfg = data
    monkeypatch.chdir(root)
    (root / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    seen = {}

    def fake_launch(cmd):                     # stands in for streamlit: an "examiner" uploads a doc into the sandbox
        sb = A.load_app_config(cmd[cmd.index("--config") + 1])
        seen["cmd"] = cmd
        A.save_upload("Z_upload.txt", b"Upload\n\nA 3 GW link in 2025.\n", sb["paths"]["raw"])
        seen["stats"] = A.ingest(sb, enrich=False, indexes=False)

    res = S.run("config.yaml", "sb", launch=fake_launch)
    assert res["unchanged"] and seen["stats"]["new"] == 1
    assert "streamlit" in seen["cmd"] and seen["cmd"][-1] == "sb/config.yaml"
    assert not (root / "sb").exists()                                  # disposable by default
    S.run("config.yaml", "sb", keep=True, launch=lambda cmd: None)
    assert (root / "sb" / S.MARKER).exists()
    S.run("config.yaml", "sb", launch=lambda cmd: None)                # a kept sandbox is replaced, then removed
    assert not (root / "sb").exists()


def test_app_sandbox_never_deletes_unmarked_folder(tmp_path):
    from nlpinv import app_sandbox as S
    (tmp_path / "x").mkdir()
    with pytest.raises(SystemExit):
        S.remove_sandbox(tmp_path / "x")
    assert (tmp_path / "x").exists()
