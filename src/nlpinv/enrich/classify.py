"""Document-type classification -> Document.doc_type.

Methods (all on MiniLM embeddings of title + leading text, except the rule baseline):
  rule      baseline: majority label among *other* docs with the same (fmt, publisher), else same fmt, else global majority
  seeds     zero-shot-style: nearest class description from config (`enrich.classify.seeds`); uses no labelled docs
  centroid  class prototype = seed embedding + mean of the labelled docs of that class; nearest prototype
  knn       nearest labelled doc(s)
Evaluation is leave-one-out over the 35 hand-assigned labels in `data/labels/doc_types.csv` (a doc's exact duplicates are
held out with it, so P01/P16 cannot help each other). It never reads eval/test.jsonl. The labels were assigned by the
author/assistant from titles, publishers and notes, so the numbers are a dev-set sanity check, not an independent test.

    python -m nlpinv.enrich.classify --eval      # writes reports/results/doc_type_loo.json / .csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

METHODS = ("rule", "seeds", "centroid", "knn")


# ---------- inputs ----------
def doc_text(doc: dict, chunks: list[dict], n_chars: int) -> str:
    """Classifier input: title, CSV column names, then the leading chunks up to n_chars."""
    parts = [doc.get("title") or doc.get("doc_id", "")]
    cols = (doc.get("meta") or {}).get("columns")
    if cols:
        parts.append("Columns: " + ", ".join(map(str, cols[:30])))
    body = " ".join(c["text"] for c in chunks[:6])
    return (". ".join(parts) + ". " + body)[:n_chars]


def text_hash(chunks: list[dict]) -> str:
    return hashlib.sha256("\n".join(" ".join(c["text"].split()).lower() for c in chunks).encode()).hexdigest()


def load_labels(path: str | Path) -> dict[str, str]:
    with open(path, encoding="utf-8", newline="") as f:
        return {r["doc_id"]: r["doc_type"] for r in csv.DictReader(f)}


# ---------- pure classifiers (numpy in, label out) ----------
def rule_predict(fmt: str, publisher: str, train: list[tuple[str, str, str]], fallback: str) -> str:
    """Majority label of training docs sharing (fmt, publisher); else sharing fmt; else global majority (`fallback`)."""
    for match in (lambda f, p: (f, p) == (fmt, publisher), lambda f, p: f == fmt):
        votes = Counter(lab for f, p, lab in train if match(f, p))
        if votes:
            return sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return fallback


def class_scores(x: np.ndarray, labels: list[str], seeds: np.ndarray, train_x: np.ndarray, train_y: list[str],
                 method: str, seed_weight: float = 1.0, k: int = 1) -> np.ndarray:
    """Score per label in `labels` order (higher = better) for unit vector x."""
    if method == "seeds":
        return seeds @ x
    if method == "centroid":
        protos = []
        for i, lab in enumerate(labels):
            idx = [j for j, y in enumerate(train_y) if y == lab]
            v = seed_weight * seeds[i] + (train_x[idx].mean(axis=0) if idx else 0.0)
            protos.append(v / (np.linalg.norm(v) or 1.0))
        return np.stack(protos) @ x
    if method == "knn":
        sims = train_x @ x
        order = np.argsort(-sims)[:k]
        sc = np.zeros(len(labels))
        for j in order:
            sc[labels.index(train_y[j])] += sims[j]
        return sc
    raise ValueError(method)


def predict_label(x, labels, seeds, train_x, train_y, method, **kw) -> str:
    return labels[int(np.argmax(class_scores(x, labels, seeds, train_x, train_y, method, **kw)))]


def leave_one_out(ids: list[str], X: np.ndarray, y: list[str], fmt: list[str], pub: list[str], group: list[str],
                  labels: list[str], seeds: np.ndarray, seed_weight: float = 1.0, k: int = 1) -> dict:
    """Per-method predictions for every doc, training on all docs outside its duplicate group."""
    preds = {m: [] for m in METHODS}
    majority = Counter(y).most_common(1)[0][0]
    for i in range(len(ids)):
        tr = [j for j in range(len(ids)) if group[j] != group[i]]
        trX, trY = X[tr], [y[j] for j in tr]
        preds["rule"].append(rule_predict(fmt[i], pub[i], [(fmt[j], pub[j], y[j]) for j in tr], majority))
        for m in ("seeds", "centroid", "knn"):
            preds[m].append(predict_label(X[i], labels, seeds, trX, trY, m, seed_weight=seed_weight, k=k))
    return preds


def summarise(y: list[str], preds: dict[str, list[str]], labels: list[str]) -> dict:
    out = {}
    for m, p in preds.items():
        acc = sum(a == b for a, b in zip(y, p)) / len(y)
        per = {}
        for lab in labels:
            idx = [i for i, t in enumerate(y) if t == lab]
            per[lab] = {"n": len(idx), "recall": (sum(p[i] == lab for i in idx) / len(idx)) if idx else None}
        macro = [v["recall"] for v in per.values() if v["recall"] is not None]
        out[m] = {"accuracy": round(acc, 4), "macro_recall": round(sum(macro) / len(macro), 4), "per_class": per}
    return out


# ---------- store-facing ----------
def prepare(entries: dict[str, dict], sources: dict[str, dict], cfg: dict):
    """Collect per-doc features from store entries. Returns ids, texts, fmt, publisher, duplicate-group keys."""
    c = cfg["enrich"]["classify"]
    ids, texts, fmt, pub, grp = [], [], [], [], []
    for e in sorted(entries.values(), key=lambda e: e["doc"]["doc_id"]):
        d = e["doc"]
        ids.append(d["doc_id"])
        texts.append(doc_text(d, e["chunks"], c["text_chars"]))
        fmt.append(d["fmt"])
        pub.append((sources.get(d["file"]) or {}).get("publisher", ""))
        grp.append(text_hash(e["chunks"]))
    return ids, texts, fmt, pub, grp


def classify_docs(entries: dict[str, dict], sources: dict[str, dict], cfg: dict, only: set[str] | None = None) -> dict[str, str]:
    """doc_id -> predicted doc_type. Each labelled doc is predicted leave-one-out (trained without itself and its exact
    duplicates), so the stored label is an honest prediction; unlabelled docs use all labelled docs."""
    from ..models import embed
    ec = cfg["enrich"]
    c = ec["classify"]
    labels = ec["doc_types"]
    gold = load_labels(ec["doc_labels"])
    ids, texts, fmt, pub, grp = prepare(entries, sources, cfg)
    emb_name = cfg["models"]["embedding"]
    X = embed(texts, emb_name)
    seeds = embed([c["seeds"][l] for l in labels], emb_name)
    lab_idx = [i for i, d in enumerate(ids) if d in gold]
    majority = Counter(gold[ids[i]] for i in lab_idx).most_common(1)[0][0] if lab_idx else labels[0]
    out = {}
    for i, d in enumerate(ids):
        if only is not None and d not in only:
            continue
        tr = [j for j in lab_idx if grp[j] != grp[i]]
        trX, trY = X[tr], [gold[ids[j]] for j in tr]
        method = c.get("method", "centroid")
        if method == "rule":
            out[d] = rule_predict(fmt[i], pub[i], [(fmt[j], pub[j], gold[ids[j]]) for j in tr], majority)
        else:
            out[d] = predict_label(X[i], labels, seeds, trX, trY, method, seed_weight=c["seed_weight"], k=c["k"])
    return out


def evaluate(cfg: dict, out_dir: str | Path = "reports/results") -> dict:
    from ..ingest.build import _load_sources
    from ..ingest.store import Store
    from ..models import embed
    ec = cfg["enrich"]
    c = ec["classify"]
    labels = ec["doc_types"]
    gold = load_labels(ec["doc_labels"])
    store = Store(Path(cfg["paths"]["index"]) / "store.jsonl")
    sources = _load_sources(Path(cfg["paths"]["sources"]))
    ids, texts, fmt, pub, grp = prepare(store.entries, sources, cfg)
    keep = [i for i, d in enumerate(ids) if d in gold]
    ids, texts, fmt, pub, grp = ([v[i] for i in keep] for v in (ids, texts, fmt, pub, grp))
    y = [gold[d] for d in ids]
    emb_name = cfg["models"]["embedding"]
    X = embed(texts, emb_name)
    seeds = embed([c["seeds"][l] for l in labels], emb_name)
    preds = leave_one_out(ids, X, y, fmt, pub, grp, labels, seeds, c["seed_weight"], c["k"])
    res = {"n_docs": len(ids), "labels": labels, "embedding": emb_name, "k": c["k"], "seed_weight": c["seed_weight"],
           "protocol": "leave-one-out, exact duplicates held out together; dev-set sanity check on author-assigned labels",
           "methods": summarise(y, preds, labels),
           "errors": {m: [{"doc_id": d, "gold": g, "pred": p} for d, g, p in zip(ids, y, preds[m]) if g != p] for m in METHODS}}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "doc_type_loo.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(out / "doc_type_loo.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "gold"] + list(METHODS))
        for i, d in enumerate(ids):
            w.writerow([d, y[i]] + [preds[m][i] for m in METHODS])
    return res


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--eval", action="store_true", help="leave-one-out evaluation -> reports/results/doc_type_loo.*")
    a = ap.parse_args(argv)
    res = evaluate(load_config(a.config))
    for m, v in res["methods"].items():
        print(f"{m:9} accuracy {v['accuracy']:.3f}  macro-recall {v['macro_recall']:.3f}")
    for m, errs in res["errors"].items():
        print(m, "errors:", [(e["doc_id"], e["gold"], e["pred"]) for e in errs])


if __name__ == "__main__":
    main()
