"""Intent experiments (T07): rules vs TF-IDF+LR vs fine-tuned encoders (full FT and LoRA), 3 seeds.

Selection uses ONLY the validation split of data/train/intent.jsonl (family-wise, see intent.split_groups):
  1. TF-IDF + LR: C from nlu.intent.tfidf.C_grid.
  2. Full fine-tuning: for each base in nlu.intent.candidates, lr from full.lr_grid (mean val macro-F1 over seeds).
  3. LoRA: on the base whose selected full-FT config has the best mean val macro-F1; lr from lora.lr_grid.
  4. The saved model (models/intent) is the best seed of the config with the best mean val macro-F1 over 2 and 3.
eval/dev.jsonl and the paraphrase evaluation set (nlu.intent.paraphrase_eval: 50 informal queries, AI-drafted,
author-reworded and label-reviewed) are scored after selection, as extra held-out checks. `paraphrase_eval_clean` is
the same set without the items the overlap check links to a training query (lexical hit or embedding flag; see
overlap.paraphrase_vs_train_ids). Dev conflict/missing questions have no intent label and are only listed with their
predictions. eval/test.jsonl is not read here (overlap.run reads its questions only to report overlap ids).

Writes reports/results/intent.csv (one row per model config x split), intent.json (selection logs, confusion
matrices, per-query dev predictions) and intent.md (summary table).
CLI: python -m nlpinv.nlu.experiments [--config config.yaml]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
from pathlib import Path

import numpy as np

from . import intent as I

SPLITS = ("val", "dev", "paraphrase_eval", "paraphrase_eval_clean")


def _empty_cuda():
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def eval_sets(cfg: dict, val: list[dict], labels: list[str], exclude_ids=()) -> tuple[dict, list[dict]]:
    """Scored sets {name: [{id, text, label}]} and the dev questions without an intent label (conflict/missing)."""
    dev = I.read_jsonl("eval/dev.jsonl")
    dev_scored = [{"id": r["id"], "text": r["question"], "label": r["type"]} for r in dev if r["type"] in labels]
    dev_other = [{"id": r["id"], "text": r["question"], "type": r["type"]} for r in dev if r["type"] not in labels]
    para = [{"id": r["id"], "text": r["question"], "label": r["label"]}
            for r in I.read_jsonl(cfg["nlu"]["intent"]["paraphrase_eval"])]
    clean = [r for r in para if r["id"] not in set(exclude_ids)]
    return {"val": val, "dev": dev_scored, "paraphrase_eval": para, "paraphrase_eval_clean": clean}, dev_other


def score_all(predict, sets: dict, labels: list[str]) -> dict:
    out = {}
    for name, rows in sets.items():
        pred = predict([r["text"] for r in rows]) if rows else []
        s = I.scores([r["label"] for r in rows], pred, labels)
        s["pred"] = pred
        out[name] = s
    return out


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return round(statistics.mean(vals), 4), round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0


def sum_confusion(runs: list[dict], split: str):
    ms = [r["scores"][split]["confusion"] for r in runs if r["scores"][split]["confusion"]]
    if not ms:
        return None
    return {"labels": ms[0]["labels"], "matrix": np.sum([m["matrix"] for m in ms], axis=0).tolist(),
            "note": f"summed over {len(ms)} seeds"}


def run(cfg: dict, out_dir: str = "reports/results") -> dict:
    ic = cfg["nlu"]["intent"]
    labels = list(ic["labels"])
    rows = I.read_jsonl(ic["train"])
    train, val = I.split_groups(rows, ic["val_fraction"], ic["split_seed"])
    from .overlap import paraphrase_vs_train_ids
    from .overlap import run as overlap_run
    ov = overlap_run(cfg, embed=True, out_dir=out_dir)        # also refreshes reports/results/intent_overlap.json
    if not ov["passed"]:
        raise SystemExit(f"training data overlaps dev/test: {ov['failures'][:3]}")
    excluded = paraphrase_vs_train_ids(ov)
    sets, dev_other = eval_sets(cfg, val, labels, excluded)
    assert not ({r["group"] for r in train} & {r["group"] for r in val})
    log = logging.getLogger("intent")
    res = {"data": {"train": len(train), "val": len(val), "groups_train": len({r["group"] for r in train}),
                    "groups_val": len({r["group"] for r in val}), "dev_scored": len(sets["dev"]),
                    "paraphrase_eval": len(sets["paraphrase_eval"]),
                    "paraphrase_eval_clean": len(sets["paraphrase_eval_clean"]),
                    "paraphrase_excluded_from_clean": excluded,
                    "paraphrase_overlap_reported": ov["eval_set_overlap"],
                    "paraphrase_flagged_for_review": [f for f in ov.get("flagged_for_review", [])
                                                      if f["query_set"] == "paraphrase_eval"],
                    "label_counts_train": {l: sum(r["label"] == l for r in train) for l in labels},
                    "label_counts_val": {l: sum(r["label"] == l for r in val) for l in labels}},
           "models": {}}
    all_texts = {name: [r["text"] for r in rs] for name, rs in sets.items()}

    # 1. rules (T06 Router.classify); they cannot produce `multihop`
    from ..retrieval.index import load_retrievers
    from ..retrieval.router import Router
    router = Router(load_retrievers(cfg, names=("graph",)), cfg)
    rule_pred = lambda xs: [router.classify(x) for x in xs]
    res["models"]["rules"] = {"kind": "baseline", "scores": score_all(rule_pred, sets, labels),
                              "note": "T06 hand-written rules; never predict multihop"}

    # 2. TF-IDF + LR
    pipe, sel = I.fit_tfidf(train, val, ic["tfidf"], labels)
    res["models"]["tfidf_lr"] = {"kind": "baseline", "selection": sel,
                                 "scores": score_all(lambda xs: [str(p) for p in pipe.predict(xs)], sets, labels)}

    # 3. fine-tuning
    def run_config(base, mode, hp_base, lr, lora_cfg=None):
        runs, best_run = [], None
        for seed in ic["seeds"]:
            hp = dict(hp_base, lr=lr)
            log.warning("train %s %s lr=%s seed=%s", base, mode, lr, seed)
            r = I.train(base, train, val, labels, mode, hp, seed, ic["max_length"], lora_cfg)
            pred_fn = lambda xs, r=r: [labels[i] for i in I.predict_logits(r["model"], r["tokenizer"], xs, ic["max_length"]).argmax(1)]
            sc = score_all(pred_fn, sets, labels)
            r["model"].to("cpu")            # free the GPU so the next run's peak memory is its own
            _empty_cuda()
            info = {k: r[k] for k in ("history", "best_epoch", "trainable_params", "total_params", "train_seconds",
                                      "peak_gpu_mb", "device")}
            info.update(seed=seed, scores=sc)
            runs.append(info)
            if best_run is None or sc["val"]["macro_f1"] > best_run[0]:
                best_run = (sc["val"]["macro_f1"], seed, r)
            else:
                del r
        mean_f1 = statistics.mean(x["scores"]["val"]["macro_f1"] for x in runs)
        return runs, mean_f1, best_run

    saved = {"val_macro_f1_mean": -1.0}

    def consider_save(name, base, mode, lr, mean_f1, best_run):
        if mean_f1 > saved["val_macro_f1_mean"]:
            f1, seed, r = best_run
            meta = {"name": name, "base": base, "mode": mode, "lr": lr, "seed": seed, "labels": labels,
                    "max_length": ic["max_length"], "val_macro_f1": f1, "val_macro_f1_mean_over_seeds": mean_f1,
                    "selected_on": "validation split of " + ic["train"]}
            I.save(r["model"], r["tokenizer"], ic["model_dir"], meta)
            saved.clear()
            saved.update(meta, val_macro_f1_mean=mean_f1)

    full_best = {}
    for base in ic["candidates"]:
        short = base.split("/")[-1]
        cands = []
        for lr in ic["full"]["lr_grid"]:
            runs, mean_f1, best_run = run_config(base, "full", ic["full"], lr)
            name = f"full_{short}_lr{lr:g}"
            res["models"][name] = {"kind": "finetune", "base": base, "mode": "full", "lr": lr, "runs": runs,
                                   "val_macro_f1_mean": mean_f1}
            cands.append((mean_f1, name))
            consider_save(name, base, "full", lr, mean_f1, best_run)
            del best_run
        chosen = max(cands)  # ties: larger name, deterministic
        for _, n in cands:
            res["models"][n]["selected_lr_for_base"] = n == chosen[1]
        full_best[base] = chosen

    lora_base = max(full_best, key=lambda b: full_best[b][0])
    res["lora_base"] = lora_base
    lcands = []
    for lr in ic["lora"]["lr_grid"]:
        runs, mean_f1, best_run = run_config(lora_base, "lora", ic["lora"], lr, ic["lora"])
        name = f"lora_{lora_base.split('/')[-1]}_lr{lr:g}"
        res["models"][name] = {"kind": "finetune", "base": lora_base, "mode": "lora", "lr": lr, "runs": runs,
                               "val_macro_f1_mean": mean_f1}
        lcands.append((mean_f1, name))
        consider_save(name, lora_base, "lora", lr, mean_f1, best_run)
        del best_run
    lchosen = max(lcands)
    for _, n in lcands:
        res["models"][n]["selected_lr_for_base"] = n == lchosen[1]
    res["saved_model"] = {k: v for k, v in saved.items()}

    # dev questions without an intent label: list the predictions of the saved model and baselines
    m = I.IntentModel(ic["model_dir"])
    other = [r["text"] for r in dev_other]
    res["dev_conflict_missing"] = [
        {**r, "saved_model": p[0], "tfidf_lr": t, "rules": u}
        for r, p, t, u in zip(dev_other, m.predict(other) if other else [], [str(p) for p in pipe.predict(other)] if other else [],
                              rule_pred(other))]
    res["dev_per_query"] = [
        {"id": r["id"], "gold": r["label"], "saved_model": p[0],
         "tfidf_lr": res["models"]["tfidf_lr"]["scores"]["dev"]["pred"][i],
         "rules": res["models"]["rules"]["scores"]["dev"]["pred"][i]}
        for i, (r, p) in enumerate(zip(sets["dev"], m.predict(all_texts["dev"])))]
    res["paraphrase_per_query"] = [
        {"id": r["id"], "gold": r["label"], "saved_model": p[0],
         "tfidf_lr": res["models"]["tfidf_lr"]["scores"]["paraphrase_eval"]["pred"][i],
         "rules": res["models"]["rules"]["scores"]["paraphrase_eval"]["pred"][i],
         "in_clean_subset": r["id"] not in excluded}
        for i, (r, p) in enumerate(zip(sets["paraphrase_eval"], m.predict(all_texts["paraphrase_eval"])))]
    write(res, labels, out_dir)
    return res


def table_rows(res: dict) -> list[dict]:
    out = []
    for name, m in res["models"].items():
        for split in SPLITS:
            if m["kind"] == "baseline":
                s = m["scores"][split]
                if not s["n"]:
                    continue
                out.append({"model": name, "base": "", "mode": name, "lr": "", "selected": True, "split": split,
                            "n": s["n"], "n_seeds": 1, "accuracy_mean": round(s["accuracy"], 4), "accuracy_std": 0.0,
                            "macro_f1_mean": round(s["macro_f1"], 4), "macro_f1_std": 0.0, "trainable_params": "",
                            "total_params": "", "train_seconds_mean": "", "peak_gpu_mb": ""})
            else:
                rs = m["runs"]
                if not rs[0]["scores"][split]["n"]:
                    continue
                am, asd = agg([r["scores"][split]["accuracy"] for r in rs])
                fm, fsd = agg([r["scores"][split]["macro_f1"] for r in rs])
                tm, _ = agg([r["train_seconds"] for r in rs])
                pk = [r["peak_gpu_mb"] for r in rs if r["peak_gpu_mb"] is not None]
                out.append({"model": name, "base": m["base"], "mode": m["mode"], "lr": m["lr"],
                            "selected": m.get("selected_lr_for_base", False), "split": split,
                            "n": rs[0]["scores"][split]["n"], "n_seeds": len(rs), "accuracy_mean": am,
                            "accuracy_std": asd, "macro_f1_mean": fm, "macro_f1_std": fsd,
                            "trainable_params": rs[0]["trainable_params"], "total_params": rs[0]["total_params"],
                            "train_seconds_mean": tm, "peak_gpu_mb": max(pk) if pk else ""})
    return out


def write(res: dict, labels: list[str], out_dir: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = table_rows(res)
    with (out / "intent.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    js = json.loads(json.dumps(res, default=float))
    for name, m in js["models"].items():   # confusion matrices: baselines as is, fine-tuned summed over seeds
        if m["kind"] == "finetune":
            m["confusion"] = {s: sum_confusion(res["models"][name]["runs"], s) for s in SPLITS}
            for r in m["runs"]:
                for s in r["scores"].values():
                    s.pop("confusion", None)
    (out / "intent.json").write_text(json.dumps(js, indent=2), encoding="utf-8")
    md = markdown(res, rows)
    (out / "intent.md").write_text("\n".join(md) + "\n", encoding="utf-8")


LIMITATIONS = [
    "Training and validation queries (data/train/intent.jsonl) and the paraphrase evaluation set are AI-drafted "
    "(the paraphrase set was reworded and label-reviewed by the author), and eval/dev.jsonl was AI-drafted and "
    "author-reviewed. Intent results may therefore be optimistic for real users' phrasing.",
    "Validation comes from the same distribution as training (families kept apart, but same writer and style).",
    "Dev has only 13 questions with an intent label: one question moves accuracy by 0.077.",
    "Known dev errors of the saved model, left as is (dev is a check, not tuning data): d001-d003 are long two-part "
    "exact questions (\"how much ..., and when?\") that the model labels multihop; the training data has few exact "
    "questions joined by \"and\".",
    "Macro-F1 averages over the labels present in gold or predictions (sklearn default), so on small sets it can "
    "exceed accuracy.",
]


def markdown(res: dict, rows: list[dict]) -> list[str]:
    d = res["data"]
    sm = res["saved_model"]
    cells = {}
    for r in rows:
        if r["selected"]:
            cells.setdefault(r["model"], {"row": r})[r["split"]] = r
    def pm(r, k):
        if r is None:
            return "–"
        return f"{r[k + '_mean']:.3f} ± {r[k + '_std']:.3f}" if r["n_seeds"] > 1 else f"{r[k + '_mean']:.3f}"
    md = ["# Intent classification (T07)", "",
          "Generated by `python -m nlpinv.nlu.experiments`; all numbers below come from reports/results/intent.json.", "",
          f"- Data: {d['train']} train / {d['val']} validation queries ({d['groups_train']} / {d['groups_val']} "
          f"paraphrase families, split by family), dev {d['dev_scored']} questions with an intent label, paraphrase "
          f"eval {d['paraphrase_eval']} queries (clean subset {d['paraphrase_eval_clean']}: without the "
          f"{len(d['paraphrase_excluded_from_clean'])} items the overlap check links to a training query: "
          f"{', '.join(d['paraphrase_excluded_from_clean'])}).",
          "- Model selection (learning rate, base model, LoRA base, saved seed, TF-IDF C) on the validation split only; "
          "dev and the paraphrase set are scored afterwards. Fine-tuned: mean ± std over "
          f"{len(next(iter(m for m in res['models'].values() if m['kind'] == 'finetune'))['runs'])} seeds at the "
          "selected learning rate. Rules never predict multihop.",
          f"- Saved model: `{sm.get('name')}` seed {sm.get('seed')}, the seed with the best validation macro-F1 "
          f"({sm.get('val_macro_f1', 0):.3f}) within the config with the best mean validation macro-F1.", "",
          "| model | val acc | val F1 | dev acc | dev F1 | paraphrase eval acc | paraphrase eval F1 | "
          "paraphrase clean acc | paraphrase clean F1 | trainable params | train s | peak GPU MB |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, c in cells.items():
        r = c["row"]
        g = lambda sp, k: pm(c.get(sp), k)
        md.append(f"| {name} | {g('val', 'accuracy')} | {g('val', 'macro_f1')} | {g('dev', 'accuracy')} | "
                  f"{g('dev', 'macro_f1')} | {g('paraphrase_eval', 'accuracy')} | {g('paraphrase_eval', 'macro_f1')} | "
                  f"{g('paraphrase_eval_clean', 'accuracy')} | {g('paraphrase_eval_clean', 'macro_f1')} | "
                  f"{r['trainable_params'] or '–'} | {r['train_seconds_mean'] or '–'} | {r['peak_gpu_mb'] or '–'} |")
    md += ["", "Not-selected learning rates are in intent.csv (`selected` = False).", "",
           "## Paraphrase set overlap (reported, not dropped)", ""]
    for h in d["paraphrase_overlap_reported"]:
        md.append(f"- {h['query_id']} vs {h['ref_set']} {h['ref_id']}: {', '.join(h['reasons'])} "
                  f"(Jaccard {h['jaccard']}, trigram {h['trigram']})")
    for f in d["paraphrase_flagged_for_review"]:
        md.append(f"- {f['query_id']} vs {f['ref_set']} {f['ref_id']}: embedding cosine {f['cosine']} (review flag)")
    md += ["", "## Limitations", ""] + [f"- {x}" for x in LIMITATIONS]
    return md


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="reports/results")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    res = run(load_config(a.config), a.out)
    print(Path(a.out, "intent.md").read_text(encoding="utf-8"))
    print(json.dumps(res["saved_model"], indent=2))


if __name__ == "__main__":
    main()
