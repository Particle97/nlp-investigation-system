"""Query intent classifier (T07, exam §4C): fine-tuned small encoder vs TF-IDF + LogisticRegression vs T06 rules.

Labels (config nlu.intent.labels): exact | semantic | temporal | relational | multihop.
The router has no `multihop` strategy: `make_intent_fn` maps it through nlu.intent.to_router (multihop -> default);
T08 reads the raw label with `predict`.

Data: data/train/intent.jsonl, split by paraphrase family (`group`) into train / validation, stratified by label.
All training and model selection use that split only; eval/dev.jsonl and the human-written set are extra checks.

Training: plain PyTorch loop, AdamW + linear warmup/decay, best epoch by validation macro-F1.
  mode "full"  all encoder weights + classification head
  mode "lora"  peft LoRA adapters on attention query/value + the head (merged into the weights when saved)
Experiments (all models, seeds, metrics): python -m nlpinv.nlu.experiments
Predict:  python -m nlpinv.nlu.intent "Who operates Hornsea 2?"
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import os
import random
import time
from pathlib import Path

import numpy as np

# transformers 5 "hub kernels" re-kernelize the model on every train()/eval() switch and query the Hugging Face API
# each time (hit the 429 rate limit during training on 2026-12-13). Plain PyTorch layers are enough for these small
# encoders and keep runs offline and reproducible. Set before any from_pretrained; an explicit env value wins.
os.environ.setdefault("USE_HUB_KERNELS", "NO")


# ---- data ------------------------------------------------------------------------------
def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def split_groups(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Family-wise split, stratified by label: each label keeps round(val_fraction * n_groups) groups for validation
    (at least 1 when it has 2+ groups). A group never appears on both sides."""
    rng = random.Random(seed)
    by_label: dict[str, list[str]] = {}
    for r in rows:
        g = by_label.setdefault(r["label"], [])
        if r["group"] not in g:
            g.append(r["group"])
    val_groups = set()
    for label in sorted(by_label):
        gs = sorted(by_label[label])
        rng.shuffle(gs)
        n = round(val_fraction * len(gs))
        if len(gs) >= 2:
            n = min(max(n, 1), len(gs) - 1)
        else:
            n = 0
        val_groups.update(gs[:n])
    train = [r for r in rows if r["group"] not in val_groups]
    val = [r for r in rows if r["group"] in val_groups]
    return train, val


def scores(gold: list[str], pred: list[str], labels: list[str]) -> dict:
    """accuracy, macro-F1 (over the labels present in gold or pred, sklearn's default), confusion matrix over `labels`."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    if not gold:
        return {"n": 0, "accuracy": None, "macro_f1": None, "confusion": None}
    cm = confusion_matrix(gold, pred, labels=labels)
    return {"n": len(gold), "accuracy": float(accuracy_score(gold, pred)),
            "macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)),
            "confusion": {"labels": labels, "matrix": cm.tolist()}}


# ---- TF-IDF + LogisticRegression baseline ----------------------------------------------
def fit_tfidf(train: list[dict], val: list[dict], tc: dict, labels: list[str]) -> tuple[object, dict]:
    """Pick C on validation macro-F1 (ties: smaller C). Returns the pipeline and the selection log."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    log, best = [], None
    for C in tc["C_grid"]:
        pipe = make_pipeline(TfidfVectorizer(ngram_range=tuple(tc["ngram_range"]), min_df=tc["min_df"], sublinear_tf=True),
                             LogisticRegression(alpha=1.0 / float(C), max_iter=2000))
        pipe.fit([r["text"] for r in train], [r["label"] for r in train])
        s = scores([r["label"] for r in val], list(pipe.predict([r["text"] for r in val])), labels)
        log.append({"C": C, "val_macro_f1": s["macro_f1"], "val_accuracy": s["accuracy"]})
        if best is None or s["macro_f1"] > best[0]:
            best = (s["macro_f1"], C, pipe)
    return best[2], {"selected_C": best[1], "grid": log}


# ---- fine-tuning --------------------------------------------------------------------------
def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(base: str, labels: list[str], mode: str, lc: dict | None = None):
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)})
    if mode == "lora":
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=lc["r"], lora_alpha=lc["alpha"],
                                                 lora_dropout=lc["dropout"], target_modules=list(lc["target_modules"])))
    elif mode != "full":
        raise ValueError(f"mode must be full or lora, not {mode!r}")
    return model


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return train, total


def _batches(texts, ys, bs, tok, max_length, device, shuffle, rng):
    import torch
    idx = list(range(len(texts)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        enc = tok([texts[j] for j in b], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        y = torch.tensor([ys[j] for j in b], device=device) if ys is not None else None
        yield enc, y


def predict_logits(model, tok, texts: list[str], max_length: int, bs: int = 64):
    import torch
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for enc, _ in _batches(texts, None, bs, tok, max_length, device, False, None):
            out.append(model(**enc).logits.float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, model.config.num_labels))


def train(base: str, train_rows: list[dict], val_rows: list[dict], labels: list[str], mode: str, hp: dict,
          seed: int, max_length: int, lora_cfg: dict | None = None, device: str | None = None,
          tokenizer=None) -> dict:
    """Fine-tune `base`; keep the epoch with the best validation macro-F1 (ties: earlier epoch).
    Returns model (best weights loaded), tokenizer, history, params, time and peak GPU memory.
    train_seconds covers all epochs including the per-epoch validation pass (same for every model)."""
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    tok = tokenizer or AutoTokenizer.from_pretrained(base)
    if device == "cuda":   # peak memory of this run only: weights + activations + optimiser state, above what was
        torch.cuda.empty_cache()   # already allocated (e.g. models kept from earlier runs)
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
    model = build_model(base, labels, mode, lora_cfg).to(device)
    trainable, total = count_params(model)
    l2i = {l: i for i, l in enumerate(labels)}
    xs, ys = [r["text"] for r in train_rows], [l2i[r["label"]] for r in train_rows]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(hp["lr"]),
                            weight_decay=float(hp["weight_decay"]))
    steps = hp["epochs"] * ((len(xs) + hp["batch_size"] - 1) // hp["batch_size"])
    sched = get_linear_schedule_with_warmup(opt, int(hp["warmup_ratio"] * steps), steps)
    rng = random.Random(seed)
    best, best_state, hist = None, None, []
    t0 = time.perf_counter()
    for ep in range(1, hp["epochs"] + 1):
        model.train()
        tot = 0.0
        for enc, y in _batches(xs, ys, hp["batch_size"], tok, max_length, device, True, rng):
            loss = torch.nn.functional.cross_entropy(model(**enc).logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
        pred = [labels[i] for i in predict_logits(model, tok, [r["text"] for r in val_rows], max_length).argmax(1)]
        s = scores([r["label"] for r in val_rows], pred, labels)
        hist.append({"epoch": ep, "train_loss": round(tot / len(xs), 4), "val_macro_f1": s["macro_f1"],
                     "val_accuracy": s["accuracy"]})
        if best is None or s["macro_f1"] > best:
            best = s["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_s = time.perf_counter() - t0
    peak = (torch.cuda.max_memory_allocated() - base_mem) / 2**20 if device == "cuda" else None
    model.load_state_dict(best_state)
    best_epoch = max(hist, key=lambda h: (h["val_macro_f1"], -h["epoch"]))["epoch"]
    return {"model": model, "tokenizer": tok, "history": hist, "best_epoch": best_epoch,
            "trainable_params": trainable, "total_params": total, "train_seconds": round(train_s, 2),
            "peak_gpu_mb": round(peak, 1) if peak is not None else None, "device": device}


def save(model, tok, out_dir, meta: dict):
    """Save a plain transformers checkpoint (LoRA adapters merged) + intent_meta.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = model
    if hasattr(m, "merge_and_unload"):
        m = copy.deepcopy(m).merge_and_unload()
    m.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "intent_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


# ---- inference ---------------------------------------------------------------------------
class IntentModel:
    def __init__(self, model_dir: str | Path, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.dir = Path(model_dir)
        if not (self.dir / "config.json").exists():
            raise FileNotFoundError(f"no intent model in {self.dir}; run python -m nlpinv.nlu.experiments")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(self.dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.dir).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        meta = self.dir / "intent_meta.json"
        self.meta = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        self.max_length = int(self.meta.get("max_length", 64))

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        lg = predict_logits(self.model, self.tok, list(texts), self.max_length)
        e = np.exp(lg - lg.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, texts: list[str]) -> list[tuple[str, dict]]:
        P = self.predict_proba(texts)
        return [(self.labels[int(p.argmax())], {l: round(float(x), 4) for l, x in zip(self.labels, p)}) for p in P]


@functools.lru_cache(maxsize=4)
def load_model(model_dir: str) -> IntentModel:
    """One cached model per directory."""
    return IntentModel(model_dir)


def predict(query: str, cfg: dict) -> tuple[str, dict]:
    """Raw model label (incl. multihop, for T08) and the label probabilities."""
    return load_model(str(cfg["nlu"]["intent"]["model_dir"])).predict([query])[0]


def make_intent_fn(cfg: dict, model: IntentModel | None = None):
    """intent_fn for Router(intent_fn=...): query -> (router intent, probabilities over model labels)."""
    to_router = dict(cfg["nlu"]["intent"].get("to_router") or {})
    m = model

    def intent_fn(query: str) -> tuple[str, dict]:
        nonlocal m
        if m is None:
            m = load_model(str(cfg["nlu"]["intent"]["model_dir"]))
        label, probs = m.predict([query])[0]
        return to_router.get(label, label), probs

    return intent_fn


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description="Predict the intent of queries with the saved model")
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    for q in a.queries:
        label, probs = predict(q, cfg)
        print(json.dumps({"query": q, "intent": label, "probs": probs}))


if __name__ == "__main__":
    main()
