"""eval.conflict_pairs on toy data: source-document rule, label parsing, agreement, finalize, validation (CPU, no models)."""
from nlpinv.eval import conflict_pairs as cp

ROWS = [{"split": "dev", "evidence_chunk_ids": ["D1#3", "D2#1"]},
        {"split": "dev", "evidence_chunk_ids": ["D4#2"]},
        {"split": "test", "evidence_chunk_ids": ["T1#1", "T2#2"]}]


def test_allowed_docs_drop_copies_of_other_splits():
    docs = {"D1": {}, "D2": {"duplicate_of": "T1"}, "D4": {}, "T1": {}, "T2": {"meta": {"near_duplicate_of": "D4"}}}
    ok, why = cp.allowed_docs(docs, ROWS, "dev")
    assert ok == ["D1"]
    assert set(why) == {"D2", "D4"}            # D2 copies a test doc; a test doc is a near-duplicate of D4


def test_allowed_docs_missing_from_store():
    ok, why = cp.allowed_docs({"D1": {}}, ROWS, "dev")
    assert ok == ["D1"] and why["D2"] == "not in the store"


def _csv(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_read_labels_skips_empty_and_rejects_unknown(tmp_path):
    p = _csv(tmp_path, "a.csv", "id,kind,note\ncp01,Period,why\ncp02,,\n")
    assert cp.read_labels(p) == {"cp01": ("period", "why")}
    bad = _csv(tmp_path, "b.csv", "id,kind,note\ncp01,regional,x\n")
    try:
        cp.read_labels(bad)
        assert False
    except SystemExit:
        pass


def test_agreement_excludes_and_lists_disagreements():
    au = {"cp01": ("period", ""), "cp02": ("entity", ""), "cp03": ("scope", "")}
    ai = {"cp01": ("period", ""), "cp02": ("scope", ""), "cp03": ("scope", ""), "cp04": ("genuine", "")}
    r = cp.agreement(au, ai, {"cp01"})
    assert r["compared"] == ["cp02", "cp03"] and r["agree"] == ["cp03"] and r["disagree"] == ["cp02"]


def test_finalize_keeps_both_labels_and_revisions():
    pairs = [{"id": f"cp0{i}", "kind": None} for i in range(1, 5)]
    au = {"cp01": ("entity", "n1"), "cp02": ("period", "n2")}
    ai = {f"cp0{i}": ("scope", f"r{i}") for i in range(1, 5)}
    out = {p["id"]: p for p in cp.finalize(pairs, au, ai, {"cp01"}, {"cp03": "genuine"},
                                          {"cp01": ("scope", "clarified")}, {"cp04"}, {"cp02": "context"})}
    assert out["cp01"]["kind"] == "scope" and out["cp01"]["labelled_by"] == "author_blind"
    assert out["cp01"]["revision"] == {"from": "entity", "to": "scope", "note": "clarified"}
    assert out["cp01"]["ai"]["reason"] == "r1"
    assert out["cp02"]["kind"] == "period" and out["cp02"]["labelled_by"] == "author" and out["cp02"]["label_note"] == "context"
    assert out["cp03"]["kind"] == "genuine" and out["cp03"]["author"]["note"] == "set after discussion"
    assert out["cp04"]["kind"] is None and "labelled_by" not in out["cp04"]


class _Corpus:
    id2row = {"D1#1": 0, "D2#1": 1}
    raw = [{"text": "Spain had 30 GW in 2022."}, {"text": "Spain had 31 GW in 2023."}]


def _side(cid, text, focus):
    a = text.index(focus)
    return {"chunk_id": cid, "sentence": text, "span": [0, len(text)], "focus": focus, "focus_span": [a, a + len(focus)]}


def test_validate_flags_bad_pairs():
    c = _Corpus
    good = {"id": "cp01", "kind": "period", "a": _side("D1#1", c.raw[0]["text"], "30 GW"),
            "b": _side("D2#1", c.raw[1]["text"], "31 GW")}
    assert cp.validate([good], c, ["D1", "D2"]) == []
    bad = {"id": "cp01", "kind": "regional", "a": dict(good["a"], sentence="Spain had 30 GW"), "b": good["b"]}
    errs = " ".join(cp.validate([bad], c, ["D1"]))
    assert "duplicate id" not in errs and "kind 'regional'" in errs and "not from an allowed" in errs and "verbatim" in errs
    same_doc = {"id": "cp02", "kind": None, "a": good["a"], "b": dict(good["a"])}
    assert "same document" in " ".join(cp.validate([same_doc], c, ["D1"]))
