"""T11 eval runner: metrics on toy data, the test-split guards, the baseline / ablation plumbing. CPU, no models."""
import json

import pytest

from nlpinv.eval import run_eval as E


def test_ndcg_item_level():
    items = [{"a", "a2"}, {"b"}]
    assert E.ndcg_at(["a", "b", "x"], items, 3) == pytest.approx(1.0)
    # a copy of the same item does not count twice
    assert E.ndcg_at(["a", "a2", "b"], items, 3) < 1.0
    assert E.ndcg_at(["x", "y"], items, 2) == 0.0
    assert E.ndcg_at(["a"], [], 3) == 0.0
    # one item, found at rank 2 -> 1/log2(3)
    assert E.ndcg_at(["x", "b"], [{"b"}], 5) == pytest.approx(1 / 1.584962500721156)


def test_ret_metrics_keys():
    m = E.ret_metrics(["P1#2", "P2#0"], [{"P2#0"}], {"P2"}, ks=(1, 2))
    assert m["recall@1"] == 0 and m["recall@2"] == 1 and m["mrr@2"] == 0.5 and m["doc_recall@8"] == 1.0


def test_token_prf_keeps_numbers_together():
    p, r, f = E.token_prf("The capacity was 4,885 MW.", "4,885 MW")
    assert r == 1.0 and 0 < p < 1 and 0 < f < 1
    assert E.token_prf("", "x") == (0.0, 0.0, 0.0)
    assert E.token_prf("1.3 GW", "1.3 GW")[2] == 1.0


def test_answer_metrics_citations_and_abstention():
    cfg = {"numbers": None}
    q = {"answerable": True, "answer": "4,885 MW"}
    gold = {"items": [{"gold": ["P17#12"]}], "gold_docs": ["P17"]}
    rec = {"abstained": False, "facts": [("x", ["P17#12", "P17#3", "P01#7"])], "inferences": []}
    import nlpinv.eval.generation_eval as G
    orig = G.gold_number_recall
    G.gold_number_recall = lambda ref, texts, cfg: (1, 1) if texts else (0, 1)
    try:
        m = E.answer_metrics(rec, q, gold, cfg)
        assert (m["n_cites"], m["cites_gold_chunk"], m["cites_gold_doc"]) == (3, 1, 2)
        m2 = E.answer_metrics(dict(rec, abstained=True), q, gold, cfg)
        assert m2["token_f1"] == 0 and m2["n_cites"] == 0 and m2["fig_got"] == 0
        assert E.answer_metrics(rec, {"answerable": False}, None, cfg) == {"abstained": False, "answerable": False}
    finally:
        G.gold_number_recall = orig


def _row(answerable, abstained, f1=0.0, got=0, tot=0):
    return {"answerable": answerable, "abstained": abstained, "token_p": f1, "token_r": f1, "token_f1": f1, "em": 0.0,
            "fig_got": got, "fig_tot": tot, "n_cites": 1, "cites_gold_chunk": 1, "cites_gold_doc": 1}


def test_summarise_answers_abstention():
    rows = [_row(True, False, 1.0, 1, 1), _row(True, True, 0.0, 0, 1), _row(False, True), _row(False, False)]
    s = E.summarise_answers(rows, n_boot=50, seed=0)
    assert s["abstain_recall"] == 0.5 and s["false_abstention_rate"] == 0.5 and s["abstain_balanced_accuracy"] == 0.5
    assert s["token_f1"] == 0.5 and s["gold_figure_recall"] == 0.5 and s["unanswerable_answered"] == 1
    assert set(s["ci95"]) >= {"abstain_balanced_accuracy", "token_f1"}


def test_test_split_refused_outside_final():
    with pytest.raises(SystemExit):
        E.load_queries("test")
    with pytest.raises(SystemExit):
        E.load_queries("other")


def test_final_test_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "R", tmp_path)
    monkeypatch.setattr(E, "FREEZE", tmp_path / "final_freeze.json")
    monkeypatch.setattr(E, "state_hash", lambda cfg: "abc")
    called = []
    monkeypatch.setattr(E, "evaluate", lambda *a, **k: called.append(a))
    cfg = tmp_path / "c.yaml"
    cfg.write_text("generation: {max_context_tokens: 2048}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no freeze"):
        E.main(["--config", str(cfg), "--final-test"])
    with pytest.raises(SystemExit, match="no --set"):
        E.main(["--config", str(cfg), "--final-test", "--set", "generation.max_context_tokens=1"])
    (tmp_path / "final_freeze.json").write_text(json.dumps({"state_hash": "zzz"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since the freeze"):
        E.main(["--config", str(cfg), "--final-test"])
    E.main(["--config", str(cfg), "--freeze"])
    assert json.loads((tmp_path / "final_freeze.json").read_text())["state_hash"] == "abc"
    E.main(["--config", str(cfg), "--final-test"])
    assert called and called[0][1] == "test"
    (tmp_path / "eval_test.json").write_text("{}")
    with pytest.raises(SystemExit, match="run once"):
        E.main(["--config", str(cfg), "--final-test"])


def test_set_override():
    cfg = {"generation": {"max_context_tokens": 2048}, "retrieval": {"top_k": 8}}
    E.set_override(cfg, "generation.max_context_tokens=1024")
    E.set_override(cfg, "retrieval.top_k=5")
    assert cfg["generation"]["max_context_tokens"] == 1024 and cfg["retrieval"]["top_k"] == 5
    with pytest.raises(SystemExit):
        E.set_override(cfg, "retrieval.nope=1")


def test_strategy_router_fixes_strategy():
    class R:
        cfg, corpus = {"x": 1}, "C"
        def search(self, q, k=None, strategy="routed", filters=None, intent=None, trace=None):
            return strategy
    r = E.StrategyRouter(R(), "bm25")
    assert r.search("q", 5) == "bm25" and r.search("q", 5, strategy="routed") == "bm25"
    assert r.corpus == "C"


def test_accept_all_verifier():
    v = E.AcceptAll()
    out = v.verify_batch([("c", ["p"]), ("d", ["q"])])
    assert [x.label for x in out] == ["supported", "supported"] and not v.is_inference(out[0].features)


def test_state_hash_changes_with_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src/nlpinv").mkdir(parents=True)
    (tmp_path / "src/nlpinv/a.py").write_text("x = 1")
    cfg = {"paths": {"index": "idx"}, "k": 1}
    h1 = E.state_hash(cfg)
    assert E.state_hash(dict(cfg, k=2)) != h1
    (tmp_path / "src/nlpinv/a.py").write_text("x = 2")
    assert E.state_hash(cfg) != h1
