"""T07 tests: intent split/baselines/training on a tiny random BERT, overlap check, NLI wrapper, router wire-up.
CPU only, no model downloads (models are built locally from a toy vocabulary)."""
import copy
import json

import numpy as np
import pytest

from nlpinv.ingest.build import load_config
from nlpinv.nlu import intent as I
from nlpinv.nlu import nli as N
from nlpinv.nlu import overlap as O

LABELS = ["exact", "semantic", "temporal", "relational", "multihop"]
WORDS = ("what is the capacity of hornsea why does grid matter when did it start who operates compare and "
         "which larger owns how many turbines explain trend since built by").split()


@pytest.fixture(scope="module")
def cfg():
    return load_config("config.yaml")


def toy_rows():
    phr = {"exact": ["what is the capacity of hornsea", "how many turbines", "capacity of hornsea"],
           "semantic": ["why does grid matter", "explain grid", "why grid"],
           "temporal": ["when did it start", "trend since", "when did hornsea start"],
           "relational": ["who operates hornsea", "which owns hornsea", "built by who"],
           "multihop": ["compare hornsea and grid", "which larger and owns", "compare and which"]}
    rows = []
    for label, ps in phr.items():
        for g in range(3):
            for j, p in enumerate(ps):
                rows.append({"id": f"{label}{g}-{j}", "text": p, "label": label, "group": f"{label}{g}"})
    return rows


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory):
    from transformers import BertConfig, BertModel, BertTokenizer
    d = tmp_path_factory.mktemp("tiny_bert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(WORDS))
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizer(str(d / "vocab.txt"))
    conf = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                      intermediate_size=32, max_position_embeddings=32)
    BertModel(conf).save_pretrained(d)          # no head, like the real base checkpoints
    tok.save_pretrained(d)
    return str(d)


# ---------- data split and metrics ----------
def test_split_keeps_families_together_and_every_label_on_both_sides():
    rows = toy_rows()
    tr, va = I.split_groups(rows, 0.34, seed=1)
    assert {r["group"] for r in tr}.isdisjoint({r["group"] for r in va})
    assert {r["label"] for r in tr} == {r["label"] for r in va} == set(LABELS)
    assert len(tr) + len(va) == len(rows)
    assert I.split_groups(rows, 0.34, seed=1) == (tr, va)        # deterministic


def test_scores_accuracy_macro_f1_and_confusion():
    s = I.scores(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
    assert s["accuracy"] == pytest.approx(2 / 3)
    assert s["macro_f1"] == pytest.approx(2 / 3)                  # F1(a)=2/3, F1(b)=2/3
    assert s["confusion"]["matrix"] == [[1, 1], [0, 1]]
    assert I.scores([], [], ["a"])["accuracy"] is None


def test_tfidf_baseline_picks_C_on_validation():
    rows = toy_rows()
    tr, va = I.split_groups(rows, 0.34, seed=1)
    pipe, sel = I.fit_tfidf(tr, va, {"ngram_range": [1, 2], "min_df": 1, "C_grid": [0.1, 10.0]}, LABELS)
    assert sel["selected_C"] in (0.1, 10.0) and len(sel["grid"]) == 2
    assert pipe.predict(["who operates hornsea"])[0] == "relational"


# ---------- fine-tuning on a tiny random BERT (CPU) ----------
@pytest.mark.parametrize("mode", ["full", "lora"])
def test_train_save_load_predict(tiny_base, tmp_path, mode, cfg):
    rows = toy_rows()
    tr, va = I.split_groups(rows, 0.34, seed=1)
    hp = {"epochs": 2, "lr": 1e-3, "batch_size": 8, "weight_decay": 0.0, "warmup_ratio": 0.0}
    lora = {"r": 2, "alpha": 4, "dropout": 0.0, "target_modules": ["query", "value"]}
    r = I.train(tiny_base, tr, va, LABELS, mode, hp, seed=0, max_length=16, lora_cfg=lora, device="cpu")
    assert len(r["history"]) == 2 and r["best_epoch"] in (1, 2) and r["peak_gpu_mb"] is None
    if mode == "lora":
        assert r["trainable_params"] < r["total_params"] / 2
    else:
        assert r["trainable_params"] == r["total_params"]
    I.save(r["model"], r["tokenizer"], tmp_path / "m", {"max_length": 16, "mode": mode})
    m = I.IntentModel(tmp_path / "m", device="cpu")
    assert m.labels == LABELS
    label, probs = m.predict(["who operates hornsea"])[0]
    assert label in LABELS and sum(probs.values()) == pytest.approx(1, abs=1e-3)
    # the saved checkpoint gives the same logits as the trained model (LoRA merged correctly)
    a = I.predict_logits(r["model"], r["tokenizer"], ["compare hornsea and grid"], 16)
    b = I.predict_logits(m.model, m.tok, ["compare hornsea and grid"], 16)
    assert np.allclose(a, b, atol=1e-4)


def test_same_seed_same_result(tiny_base):
    tr, va = I.split_groups(toy_rows(), 0.34, seed=1)
    hp = {"epochs": 1, "lr": 1e-3, "batch_size": 8, "weight_decay": 0.0, "warmup_ratio": 0.0}
    h = [I.train(tiny_base, tr, va, LABELS, "full", hp, 3, 16, device="cpu")["history"] for _ in range(2)]
    assert h[0][0]["train_loss"] == h[1][0]["train_loss"]


class FakeIntentModel:
    def __init__(self, label):
        self.label = label

    def predict(self, texts):
        return [(self.label, {self.label: 1.0}) for _ in texts]


def test_intent_fn_maps_multihop_to_router_default(cfg):
    assert I.make_intent_fn(cfg, FakeIntentModel("multihop"))("x")[0] == "default"
    assert I.make_intent_fn(cfg, FakeIntentModel("relational"))("x")[0] == "relational"


def test_router_intent_source_default_rules_and_model_switch(cfg, monkeypatch):
    from nlpinv.nlu import intent as intent_mod
    from nlpinv.retrieval import index, router
    assert cfg["retrieval"]["router"]["intent_source"] == "rules"       # default unchanged
    monkeypatch.setattr(index, "load_retrievers", lambda c, **kw: {})
    assert router.Router.load(cfg).intent_fn is None
    c2 = copy.deepcopy(cfg)
    c2["retrieval"]["router"]["intent_source"] = "model"
    real = intent_mod.make_intent_fn
    monkeypatch.setattr(intent_mod, "make_intent_fn", lambda c: real(c, FakeIntentModel("multihop")))
    r = router.Router.load(c2)
    assert r.intent_fn("anything")[0] == "default"


# ---------- overlap check ----------
def test_pair_scores_exact_jaccard_trigram():
    stop = {"the", "of", "what", "is"}
    s = O.pair_scores("What is the capacity of Hornsea 2?", "what is the CAPACITY of hornsea 2", stop)
    assert s["exact"] and s["jaccard"] == 1.0 and s["trigram"] == 1.0
    s = O.pair_scores("capacity of Hornsea 2 wind farm", "Hornsea 2 wind farm owner", stop)
    assert not s["exact"] and s["jaccard"] == pytest.approx(4 / 6, abs=1e-3) and s["trigram"] == pytest.approx(2 / 3, abs=1e-3)
    assert O.pair_scores("solar trend", "grid owner", stop)["jaccard"] == 0.0


def test_check_reports_hits_by_reason():
    q = [{"id": "q1", "text": "Who operates Hornsea 2?", "set": "train"},
         {"id": "q2", "text": "Why do ports matter?", "set": "train"}]
    refs = [{"id": "t1", "text": "who operates hornsea 2", "set": "test"}]
    hits = O.check(q, refs, set(), 0.5, 0.6)
    assert [(h["query_id"], h["ref_id"]) for h in hits] == [("q1", "t1")]
    assert set(hits[0]["reasons"]) == {"exact", "jaccard", "trigram"}


def test_real_training_set_does_not_overlap_eval(cfg):
    """Lexical leakage check on the real files (embedding flags are run by the CLI, not here)."""
    res = O.run(cfg, embed=False, out_dir=None)
    assert res["n_queries"]["train"] >= 300 and res["n_refs"]["test"] >= 50
    assert res["passed"], res["failures"][:5]


def test_paraphrase_set_overlap_is_reported_not_failed(cfg):
    """The paraphrase eval set's lexical hits are reported (2026-12-13 review); a new hit changes this list."""
    res = O.run(cfg, embed=False, out_dir=None)
    got = sorted({(h["query_id"], h["ref_set"]) for h in res["eval_set_overlap"]})
    assert got == [("h001", "test"), ("h007", "train"), ("h022", "test"), ("h025", "train"), ("h028", "train"),
                   ("h032", "train"), ("h036", "train"), ("h039", "train"), ("h040", "train")]
    assert O.paraphrase_vs_train_ids({"eval_set_overlap": res["eval_set_overlap"],
                                      "flagged_for_review": [{"query_set": "paraphrase_eval", "query_id": "h006",
                                                              "ref_set": "train"}]}) == \
        ["h006", "h007", "h025", "h028", "h032", "h036", "h039", "h040"]


def test_training_and_paraphrase_files_are_well_formed(cfg):
    rows = I.read_jsonl(cfg["nlu"]["intent"]["train"])
    assert {r["label"] for r in rows} == set(cfg["nlu"]["intent"]["labels"])
    assert len({r["id"] for r in rows}) == len(rows)
    assert all(r["source"] == "ai-generated" for r in rows)
    para = I.read_jsonl(cfg["nlu"]["intent"]["paraphrase_eval"])
    assert len(para) == 50 and [r["id"] for r in para] == [f"h{i:03d}" for i in range(1, 51)]
    assert {r["label"] for r in para} == set(cfg["nlu"]["intent"]["labels"])
    assert not {r["text"].lower() for r in rows} & {r["question"].lower() for r in para}


def test_markdown_table_has_dev_accuracy_and_paraphrase_columns():
    from nlpinv.nlu import experiments as E
    def score(acc, f1):
        return {"n": 2, "accuracy": acc, "macro_f1": f1, "confusion": None, "pred": []}
    sc = {s: score(0.5, 0.4) for s in E.SPLITS}
    res = {"data": {"train": 1, "val": 2, "groups_train": 1, "groups_val": 1, "dev_scored": 2, "paraphrase_eval": 2,
                    "paraphrase_eval_clean": 2, "paraphrase_excluded_from_clean": [], "paraphrase_overlap_reported": [],
                    "paraphrase_flagged_for_review": []},
           "saved_model": {"name": "full_x", "seed": 0, "val_macro_f1": 0.9},
           "models": {"rules": {"kind": "baseline", "scores": sc},
                      "full_x": {"kind": "finetune", "base": "b", "mode": "full", "lr": 1e-4, "selected_lr_for_base": True,
                                 "runs": [{"scores": {s: score(a, a) for s in E.SPLITS}, "trainable_params": 10,
                                           "total_params": 10, "train_seconds": 1.0, "peak_gpu_mb": None}
                                          for a in (0.6, 0.8)]}}}
    md = "\n".join(E.markdown(res, E.table_rows(res)))
    assert "| dev acc | dev F1 | paraphrase eval acc | paraphrase eval F1 |" in md
    assert "| rules | 0.500 | 0.400 | 0.500 | 0.400 | 0.500 | 0.400 |" in md
    assert "| full_x | 0.700 ± 0.141 |" in md
    assert "optimistic for real users' phrasing" in md


# ---------- NLI wrapper ----------
def tiny_nli(tiny_base, id2label):
    from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification
    conf = BertConfig.from_pretrained(tiny_base, num_labels=3, id2label=id2label,
                                      label2id={v: k for k, v in id2label.items()})
    return BertForSequenceClassification(conf), AutoTokenizer.from_pretrained(tiny_base)


def test_nli_uses_model_label_order(tiny_base):
    model, tok = tiny_nli(tiny_base, {0: "contradiction", 1: "entailment", 2: "neutral"})
    nli = N.NLI("unused", device="cpu", batch_size=2, max_length=16, model=model, tokenizer=tok)
    out = nli([("hornsea capacity", "hornsea capacity"), ("grid", "trend"), ("a", "b")])
    assert len(out) == 3 and all(set(o) == set(N.LABELS) for o in out)
    assert all(sum(o.values()) == pytest.approx(1, abs=1e-4) for o in out)
    import torch
    with torch.no_grad():
        enc = tok(["hornsea capacity"], ["hornsea capacity"], return_tensors="pt")
        p = torch.softmax(model(**enc).logits, -1)[0]
    assert out[0]["contradiction"] == pytest.approx(float(p[0]), abs=1e-5)
    assert out[0]["entailment"] == pytest.approx(float(p[1]), abs=1e-5)


def test_nli_rejects_model_without_nli_labels(tiny_base):
    model, tok = tiny_nli(tiny_base, {0: "a", 1: "b", 2: "c"})
    with pytest.raises(ValueError):
        N.NLI("unused", device="cpu", model=model, tokenizer=tok)


def test_finetune_configs_have_all_training_keys(cfg):
    ic = cfg["nlu"]["intent"]
    for mode in ("full", "lora"):
        assert {"epochs", "lr_grid", "batch_size", "weight_decay", "warmup_ratio"} <= set(ic[mode]), mode
    assert {"r", "alpha", "dropout", "target_modules"} <= set(ic["lora"])
    assert ic["candidates"][0] == cfg["models"]["intent_base"]
