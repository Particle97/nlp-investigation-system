"""One cached loader per model, shared by every module (CLAUDE.md: "model loading cached in one place per model").

Heavy imports happen inside the functions so `import nlpinv.models` is cheap and tests that never call a loader never
need a GPU or a download. Names come from `config.yaml` (`models.*`); nothing is hardcoded here.
"""
from __future__ import annotations

import logging
from functools import lru_cache

log = logging.getLogger("nlpinv.models")


@lru_cache(maxsize=1)
def device() -> str:
    """'cuda' when torch sees a GPU, else 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@lru_cache(maxsize=2)
def get_embedder(name: str):
    """SentenceTransformer (e.g. all-MiniLM-L6-v2) on the best device. Used by classification (T04) and dense retrieval (T05)."""
    from sentence_transformers import SentenceTransformer
    log.info("loading embedder %s on %s", name, device())
    return SentenceTransformer(name, device=device())


def embed(texts: list[str], name: str, batch_size: int = 64, normalize: bool = True):
    """L2-normalised float32 embeddings, shape (len(texts), dim)."""
    return get_embedder(name).encode(texts, batch_size=batch_size, normalize_embeddings=normalize,
                                     convert_to_numpy=True, show_progress_bar=False)


@lru_cache(maxsize=2)
def get_ner(name: str):
    """HF token-classification pipeline, fp32 (fp16 changes ~2% of outputs), `first` aggregation: with `simple`
    ~29% of spans were word-piece fragments on this corpus, with `first` ~4%. Fragments are then snapped to words in enrich.ner."""
    from transformers import pipeline
    log.info("loading NER %s on %s", name, device())
    return pipeline("token-classification", model=name, aggregation_strategy="first",
                    device=0 if device() == "cuda" else -1)


@lru_cache(maxsize=2)
def get_spacy(name: str, parser: bool = True):
    """spaCy pipeline. `parser=True`: tagger+parser+lemmatizer (sentences, dependencies) with its own NER disabled."""
    import spacy
    log.info("loading spaCy %s", name)
    disable = ["ner"] if parser else []
    return spacy.load(name, disable=disable)
