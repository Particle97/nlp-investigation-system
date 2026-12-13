"""NLI wrapper (T07; used by T09 contradictions and T10 verification): pretrained cross-encoder `models.nli`.

nli(premise, hypothesis) -> {"entailment": p, "neutral": p, "contradiction": p}
nli_batch([(premise, hypothesis), ...]) -> list of the same dicts
Label names come from the model's config id2label (cross-encoder/nli-deberta-v3-small: 0 contradiction,
1 entailment, 2 neutral), never from a hard-coded order. The model is loaded once per (name, device) and cached.

CLI: python -m nlpinv.nlu.nli "premise" "hypothesis"
"""
from __future__ import annotations

import argparse
import functools
import json
import os

import numpy as np

# transformers 5 "hub kernels" re-kernelize the model on every train()/eval() switch and query the Hugging Face API
# each time (hit the 429 rate limit during training on 2026-12-13). Plain PyTorch layers are enough for these small
# encoders and keep runs offline and reproducible. Set before any from_pretrained; an explicit env value wins.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

LABELS = ("entailment", "neutral", "contradiction")


class NLI:
    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 16, max_length: int = 512,
                 model=None, tokenizer=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = (model or AutoModelForSequenceClassification.from_pretrained(model_name)).to(self.device).eval()
        id2label = {int(i): str(l).lower() for i, l in self.model.config.id2label.items()}
        missing = set(LABELS) - set(id2label.values())
        if missing:
            raise ValueError(f"NLI model labels {id2label} lack {sorted(missing)}")
        self.order = [id2label[i] for i in range(len(id2label))]
        self.batch_size, self.max_length = batch_size, max_length

    def __call__(self, pairs: list[tuple[str, str]]) -> list[dict]:
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(pairs), self.batch_size):
                b = pairs[i:i + self.batch_size]
                enc = self.tok([p for p, _ in b], [h for _, h in b], padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt").to(self.device)
                probs = torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy()
                for row in probs:
                    d = dict(zip(self.order, row.astype(np.float64)))
                    out.append({l: round(float(d[l]), 6) for l in LABELS})
        return out


@functools.lru_cache(maxsize=2)
def get_nli(model_name: str, device: str | None = None, batch_size: int = 16, max_length: int = 512) -> NLI:
    return NLI(model_name, device, batch_size, max_length)


def _cfg_nli(cfg: dict | None) -> NLI:
    if cfg is None:
        from ..ingest.build import load_config
        cfg = load_config()
    nc = cfg.get("nlu", {}).get("nli", {})
    return get_nli(cfg["models"]["nli"], None, int(nc.get("batch_size", 16)), int(nc.get("max_length", 512)))


def nli(premise: str, hypothesis: str, cfg: dict | None = None) -> dict:
    return _cfg_nli(cfg)([(premise, hypothesis)])[0]


def nli_batch(pairs: list[tuple[str, str]], cfg: dict | None = None) -> list[dict]:
    return _cfg_nli(cfg)(list(pairs))


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description="NLI probabilities for a premise / hypothesis pair")
    ap.add_argument("premise")
    ap.add_argument("hypothesis")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    print(json.dumps(nli(a.premise, a.hypothesis, load_config(a.config)), indent=2))


if __name__ == "__main__":
    main()
