import copy, csv, json, sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import validate_eval as ve  # noqa: E402

FIELDS = ["doc_id", "filename", "format", "url_or_source", "licence", "publisher", "pub_date", "retrieved_date", "notes"]
CSV_TEXT = "year,note\n2023,Vineyard Wind reached full operation in the toy corpus\n2024,Second toy sentence about offshore turbines\n"
HTML_TEXT = "<html><body><p>The toy grid operator   published a curtailment report in 2023.</p></body></html>"
Q1 = "Vineyard Wind reached full operation in the toy corpus"
Q2 = "toy grid operator published a curtailment report in 2023"


WORDS = ["Which turbine model was installed first?", "How many gigawatts did Europe connect last year?",
         "Who operates the Hornsea transmission link?", "What happened to curtailment costs after 2022?",
         "Does the grid code limit export capacity?", "When was the auction for the lease area held?",
         "Which agency published the cost assessment?", "Is the cable route shared with another project?"]


DEV_WORDS = ["Name the vessel used for cable installation.", "Which port hosts the assembly yard?", "Why was the tender postponed?"]
CLAIM_WORDS = ["South Fork has a capacity of 132 MW.", "Europe added 3.8 GW offshore in 2023.", "The report covers solar only.",
               "Curtailment costs fell every year.", "Hornsea 2 was built by a Dutch utility.", "Capacity doubled between editions."]


def _idx(i):
    return i % len(WORDS)


def _write(p, rows):
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _query(i, typ, evidence, answerable=True, question=None):
    return {"id": f"q{i:03d}", "type": typ, "question": question or WORDS[_idx(i)],
            "answer": "ans", "evidence": evidence, "answerable": answerable, "notes": ""}


@pytest.fixture
def toy(tmp_path):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "eval").mkdir()
    (tmp_path / "data" / "raw" / "C01_toy.csv").write_text(CSV_TEXT, encoding="utf-8")
    (tmp_path / "data" / "raw" / "H01_toy.html").write_text(HTML_TEXT, encoding="utf-8")
    rows = [
        dict(zip(FIELDS, ["C01", "C01_toy.csv", "csv", "http://x", "CC0", "p", "2024", "2026", ""])),
        dict(zip(FIELDS, ["H01", "H01_toy.html", "html", "http://x", "CC0", "p", "2024", "2026", ""])),
        dict(zip(FIELDS, ["P05", "P05_toy.pdf", "pdf", "http://x", "Restrictive/unstated", "p", "2024", "2026", ""])),
    ]
    with open(tmp_path / "data" / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    return tmp_path


def _good_files(root, n_test=6, n_dev=2):
    ev = root / "eval"
    c1, h1 = f"C01 :: {Q1}", f"H01 :: {Q2}"
    types = ["exact", "semantic", "temporal", "relational", "multihop", "conflict"]
    test = [_query(i, types[i % 6], [c1, h1] if types[i % 6] in ("multihop", "conflict") else [c1]) for i in range(n_test)]
    test.append(_query(90, "missing", [], answerable=False, question="What is the budget of a project absent from the corpus?"))
    dev = [_query(100 + i, "exact", [c1], question=DEV_WORDS[i]) for i in range(n_dev)]
    claims = [{"claim": CLAIM_WORDS[i], "evidence_chunk_ids": [c1 if i % 2 == 0 else h1],
               "label": ve.LABELS[i % 3], "split": ve.SPLITS[i % 2]} for i in range(6)]
    _write(ev / "test.jsonl", test)
    _write(ev / "dev.jsonl", dev)
    _write(ev / "verifier_claims.jsonl", claims)
    return test, dev, claims


@pytest.fixture
def relaxed(monkeypatch):
    """Toy-sized thresholds so the fixtures stay small."""
    monkeypatch.setattr(ve, "MIN_TEST", 7)
    monkeypatch.setattr(ve, "DEV_RANGE", (2, 5))
    monkeypatch.setattr(ve, "MIN_CLAIMS", 6)
    monkeypatch.setattr(ve, "MIN_PER_LABEL", 2)
    monkeypatch.setattr(ve, "MIN_PER_SPLIT_LABEL", 1)
    ve._text_cache.clear()


def test_valid_toy_passes(toy, relaxed):
    _good_files(toy)
    errs, warns, stats = ve.validate(toy)
    assert not errs, errs
    assert stats["test"] == 7 and stats["claims"] == 6


def test_missing_file(toy, relaxed):
    errs, _, _ = ve.validate(toy)
    assert any("missing test.jsonl" in e for e in errs)


def test_too_few_test_queries(toy, relaxed):
    _good_files(toy, n_test=2)
    errs, _, _ = ve.validate(toy)
    assert any("need >=7" in e for e in errs)


def test_quote_must_match_verbatim(toy, relaxed):
    test, _, _ = _good_files(toy)
    test[0]["evidence"] = ["C01 :: a sentence that is definitely not in the document"]
    _write(toy / "eval" / "test.jsonl", test)
    errs, _, _ = ve.validate(toy)
    assert any("not found verbatim" in e for e in errs)


def test_quote_matching_ignores_whitespace_and_case(toy, relaxed):
    test, _, _ = _good_files(toy)
    test[0]["evidence"] = ["H01 :: THE toy grid operator published   a curtailment report"]
    _write(toy / "eval" / "test.jsonl", test)
    errs, _, _ = ve.validate(toy)
    assert not errs, errs


def test_restrictive_doc_absent_warns_default_errors_strict(toy, relaxed):
    test, _, _ = _good_files(toy)
    test[0]["evidence"] = ["P05 :: a quote from the gitignored restrictive pdf document"]
    _write(toy / "eval" / "test.jsonl", test)
    errs, warns, _ = ve.validate(toy)
    assert not errs, errs
    assert any("P05 file absent" in w for w in warns)
    errs, _, _ = ve.validate(toy, strict=True)
    assert any("P05" in e for e in errs)


def test_unknown_doc_and_bad_format(toy, relaxed):
    test, _, _ = _good_files(toy)
    test[0]["evidence"] = ["Z99 :: some quote that is long enough here"]
    test[1]["evidence"] = ["no separator at all"]
    _write(toy / "eval" / "test.jsonl", test)
    errs, _, _ = ve.validate(toy)
    assert any("unknown doc_id Z99" in e for e in errs)
    assert any("bad evidence format" in e for e in errs)


def test_chunk_reference_accepted(toy, relaxed):
    test, _, _ = _good_files(toy)
    test[0]["evidence"] = ["C01#3"]
    _write(toy / "eval" / "test.jsonl", test)
    errs, _, _ = ve.validate(toy)
    assert not errs, errs


def test_duplicate_questions_and_ids(toy, relaxed):
    test, _, _ = _good_files(toy)
    test[1]["question"] = test[0]["question"]
    test[2]["id"] = test[0]["id"]
    _write(toy / "eval" / "test.jsonl", test)
    errs, _, _ = ve.validate(toy)
    assert any("duplicate test:" in e for e in errs)
    assert any("duplicate id" in e for e in errs)


def test_test_dev_overlap(toy, relaxed):
    test, dev, _ = _good_files(toy)
    dev[0]["question"] = test[0]["question"].replace("?", " ?")
    _write(toy / "eval" / "dev.jsonl", dev)
    errs, _, _ = ve.validate(toy)
    assert any("test/dev overlap" in e for e in errs)


def test_answerable_rules(toy, relaxed):
    test, _, _ = _good_files(toy)
    test[0]["evidence"] = []                      # answerable but no evidence
    test[-1]["evidence"] = [f"C01 :: {Q1}"]       # missing-type with evidence
    _write(toy / "eval" / "test.jsonl", test)
    errs, _, _ = ve.validate(toy)
    assert any("needs evidence" in e for e in errs)
    assert any("unanswerable query must have empty evidence" in e for e in errs)


def test_multihop_needs_two_docs(toy, relaxed):
    test, _, _ = _good_files(toy)
    i = next(k for k, r in enumerate(test) if r["type"] == "multihop")
    test[i]["evidence"] = [f"C01 :: {Q1}"]
    _write(toy / "eval" / "test.jsonl", test)
    errs, _, _ = ve.validate(toy)
    assert any(">=2 distinct docs" in e for e in errs)


def test_bad_type_and_missing_field(toy, relaxed):
    test, _, _ = _good_files(toy)
    test[0]["type"] = "bogus"
    del test[1]["answer"]
    _write(toy / "eval" / "test.jsonl", test)
    errs, _, _ = ve.validate(toy)
    assert any("not in" in e and "bogus" in e for e in errs)
    assert any("field 'answer'" in e for e in errs)


def test_claims_label_and_coverage(toy, relaxed):
    _, _, claims = _good_files(toy)
    claims[0]["label"] = "maybe"
    for c in claims:
        if c["label"] == "contradicted":
            c["label"] = "supported"
    _write(toy / "eval" / "verifier_claims.jsonl", claims)
    errs, _, _ = ve.validate(toy)
    assert any("'maybe'" in e for e in errs)
    assert any("'contradicted' claims" in e for e in errs)


def test_invalid_json_line(toy, relaxed):
    _good_files(toy)
    with open(toy / "eval" / "dev.jsonl", "a", encoding="utf-8") as f:
        f.write("{not json}\n")
    errs, _, _ = ve.validate(toy)
    assert any("invalid JSON" in e for e in errs)


def test_committed_eval_files_validate():
    """Real data: default mode must pass on a fresh clone. Skipped until the files exist."""
    if not (ve.ROOT / "eval" / "test.jsonl").exists():
        pytest.skip("eval files not built yet")
    errs, _, _ = ve.validate(quotes=False)   # fast: schema/splits only; run scripts/validate_eval.py for the quote check
    assert not errs, errs


def test_quote_matches_across_linebreak_hyphen(toy, relaxed):
    (toy / "data" / "raw" / "C01_toy.csv").write_text(CSV_TEXT + "the value rose year-\non-year in 2023 by a lot\nsecond line of infra-\nstructure text\n", encoding="utf-8")
    test, _, _ = _good_files(toy)
    for q in ["C01 :: the value rose year-on-year in 2023", "C01 :: second line of infrastructure text"]:
        test[0]["evidence"] = [q]
        _write(toy / "eval" / "test.jsonl", test)
        ve._text_cache.clear()
        errs, _, _ = ve.validate(toy)
        assert not errs, (q, errs)


def test_claim_split_required_and_valid(toy, relaxed):
    _, _, claims = _good_files(toy)
    claims[0]["split"] = "train"
    del claims[1]["split"]
    _write(toy / "eval" / "verifier_claims.jsonl", claims)
    errs, _, _ = ve.validate(toy)
    assert sum("split" in e and "not in" in e for e in errs) >= 2


def test_claim_doc_leak_across_splits(toy, relaxed):
    _, _, claims = _good_files(toy)
    claims[0]["evidence_chunk_ids"] = [f"H01 :: {Q2}"]   # dev claim now cites a doc the test claims cite
    _write(toy / "eval" / "verifier_claims.jsonl", claims)
    errs, _, _ = ve.validate(toy)
    assert any("both 'dev' and 'test'" in e for e in errs)


def test_claim_split_label_balance(toy, relaxed, monkeypatch):
    monkeypatch.setattr(ve, "MIN_PER_SPLIT_LABEL", 2)
    _good_files(toy)
    errs, _, _ = ve.validate(toy)
    assert any("split 'dev' has only 1" in e for e in errs)


def test_minimal_pairs_with_different_labels_allowed(toy, relaxed):
    _, _, claims = _good_files(toy)
    claims[0]["claim"] = "South Fork Wind consists of 12 turbines off New York."
    claims[1]["claim"] = "South Fork Wind consists of 20 turbines off New York."
    _write(toy / "eval" / "verifier_claims.jsonl", claims)
    errs, _, _ = ve.validate(toy)
    assert not any("near-duplicate" in e for e in errs), errs


def test_identical_claim_text_rejected(toy, relaxed):
    _, _, claims = _good_files(toy)
    claims[1]["claim"] = claims[0]["claim"]
    _write(toy / "eval" / "verifier_claims.jsonl", claims)
    errs, _, _ = ve.validate(toy)
    assert any("duplicate claim text" in e for e in errs)
