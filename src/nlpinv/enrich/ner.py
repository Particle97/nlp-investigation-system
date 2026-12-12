"""Named entities -> Chunk.entities.

Primary model: Hugging Face `dslim/bert-base-NER` (transformer, labels PER/ORG/LOC/MISC) with `first` aggregation, spans
snapped to whole words, LOC mapped to GPE, MISC dropped. Rules add what the model cannot label:
PROJECT (gazetteer of wind-farm names with canonical aliases), QUANTITY (number + power/energy unit, normalised),
PERCENT, DATE. A rule span replaces only the model spans that overlap it; other model entities in the sentence stay.

Entity dict (extends the {"text","label"} contract with optional keys, all JSON-serialisable):
  text, label, start, end (char offsets in chunk.text), norm (canonical key for graph joins: "Hornsea Project Two" ->
  "Hornsea 2", "U. S." -> "United States", "Ørsted" -> "Orsted"), score (model entities),
  QUANTITY: value, unit (as written, canonical symbol), norm_value, norm_unit (power -> MW, energy -> MWh), kind
  PERCENT : value, unit "%"
CSV chunks are not run through the model and nothing is stored for them: `csv_entities` derives light entities from the
chunk's metadata at read time (`entities_of`), which keeps store.jsonl from growing by ~100k entity lists.

    python -m nlpinv.enrich.ner --eval     # P/R on data/labels/ner_dev.jsonl for several score cut-offs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

NER_RULES_VERSION = 3  # bump when the rules/post-processing below change (part of the enrichment cache key)

_APOS = "'’"
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"  # 1,234 | 1 234 (IRENA style) | 1234
_SEP = r"[\s \-‐-–]{0,2}"
# symbol units are case-sensitive; spelled-out units are not
_POWER = r"MW|GW|kW|TW|(?i:megawatts?|gigawatts?|kilowatts?|terawatts?)"
_ENERGY = r"TWh|GWh|MWh|kWh|(?i:terawatt[\s-]hours?|gigawatt[\s-]hours?|megawatt[\s-]hours?|kilowatt[\s-]hours?)"
_QTY = re.compile(rf"(?<![\w.,])(?P<num>{_NUM}){_SEP}(?P<unit>{_ENERGY}|{_POWER})(?![\w])")
_PCT = re.compile(rf"(?<![\w.,])(?P<num>{_NUM}){_SEP}(?P<unit>%|(?i:per\s?cent|percent))(?![\w])")
_UNIT_BASE = {  # canonical symbol -> (factor to base unit, base unit, kind)
    "kW": (1e-3, "MW", "power"), "MW": (1.0, "MW", "power"), "GW": (1e3, "MW", "power"), "TW": (1e6, "MW", "power"),
    "kWh": (1e-3, "MWh", "energy"), "MWh": (1.0, "MWh", "energy"), "GWh": (1e3, "MWh", "energy"),
    "TWh": (1e6, "MWh", "energy")}
_WORD_UNIT = {"kilowatt": "kW", "megawatt": "MW", "gigawatt": "GW", "terawatt": "TW",
              "kilowatt-hour": "kWh", "megawatt-hour": "MWh", "gigawatt-hour": "GWh", "terawatt-hour": "TWh"}
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_MON = r"(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_Y = r"(?P<y>19[9]\d|20[0-3]\d)"
_DATES = [
    re.compile(rf"\b(?P<d>\d{{1,2}})\s+{_MON}\.?,?\s+{_Y}\b"),
    re.compile(rf"\b{_MON}\.?\s+(?:(?P<d>\d{{1,2}}),?\s+)?{_Y}\b"),
    re.compile(rf"\bQ(?P<q>[1-4])\s?[-/ ]?\s?(?:of\s+)?{_Y}\b"),
    re.compile(rf"(?<![\d.,-]){_Y}(?![\d]|,\d|\.\d)"),
]
_STRIP = " \t\n.,;:()[]{}\"“”'‘’"
_PRIORITY = {"PROJECT": 0, "QUANTITY": 1, "PERCENT": 2, "DATE": 3}


# ---------- normalisation ----------
_TRANSLIT = str.maketrans({"\u00f8": "o", "\u00d8": "O", "\u00e6": "ae", "\u00c6": "AE", "\u00df": "ss", "\u0142": "l",
                           "\u0141": "L", "\u0111": "d", "\u0110": "D", "\u0153": "oe", "\u0152": "OE"})  # NFKD leaves these whole


def ascii_fold(text: str) -> str:
    """Strip diacritics and transliterate letters NFKD cannot decompose: 'Ørsted' -> 'Orsted'."""
    return unicodedata.normalize("NFKD", text.translate(_TRANSLIT)).encode("ascii", "ignore").decode()


def _num(v: float) -> str:
    return ("%f" % v).rstrip("0").rstrip(".")


def fold(text: str) -> str:
    """Lowercase ASCII key: diacritics stripped, punctuation -> space, whitespace collapsed ('U. S.' -> 'u s')."""
    t = ascii_fold(text).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", t)).strip()


@lru_cache(maxsize=8)
def _alias_map(items: tuple) -> dict[str, str]:
    return {fold(v): canon for canon, variants in items for v in list(variants) + [canon]}


def alias_map(cfg: dict) -> dict[str, str]:
    return _alias_map(tuple((k, tuple(v)) for k, v in cfg["enrich"]["aliases"].items()))


def canonical(text: str, label: str, cfg: dict) -> str:
    """Canonical key for graph joins. PROJECT text is resolved by the gazetteer; others via aliases, else ASCII-folded text."""
    if label == "PROJECT":
        for canon, aliases in cfg["enrich"]["projects"].items():
            if fold(text).startswith(tuple(fold(a) for a in aliases)):
                return canon
    am = alias_map(cfg)
    k = fold(text)
    if k in am:
        return am[k]
    return re.sub(r"\s+", " ", ascii_fold(text)).strip() or text


# ---------- rules ----------
@lru_cache(maxsize=4)
def _project_re(items: tuple):
    alts = []
    for canon, aliases in items:
        for a in aliases:
            alts.append(a)
    alts.sort(key=len, reverse=True)
    body = "|".join(re.escape(a) for a in alts)
    # optional trailing words: "Hornsea Project Two Offshore Wind Farm", "South Fork Wind Farm"
    return re.compile(rf"(?<![\w])(?:{body})(?:\s+(?:Offshore\s+)?(?:Wind\s+)?(?:Farm|Project|Park))?(?![\w])")


def _canon_unit(raw: str) -> str:
    """'megawatts' -> 'MW', 'terawatt hours' -> 'TWh'; symbols pass through."""
    if raw in _UNIT_BASE:
        return raw
    return _WORD_UNIT[re.sub(r"s$", "", re.sub(r"[\s-]+", "-", raw.lower()))]


def _quantity(m: re.Match) -> dict:
    unit = _canon_unit(m.group("unit"))
    factor, base, kind = _UNIT_BASE[unit]
    value = float(m.group("num").replace(",", "").replace(" ", "").replace("\u00a0", "").replace("\u202f", ""))
    return {"label": "QUANTITY", "value": value, "unit": unit, "norm_value": round(value * factor, 6), "norm_unit": base,
            "kind": kind}


def _date_norm(m: re.Match) -> str:
    g = m.groupdict()
    if g.get("q"):
        return f"{g['y']}-Q{g['q']}"
    if g.get("mon"):
        mm = _MONTHS.index(g["mon"][:3].lower()) + 1
        return f"{g['y']}-{mm:02d}" + (f"-{int(g['d']):02d}" if g.get("d") else "")
    return g["y"]


def rule_entities(text: str, cfg: dict) -> list[dict]:
    """PROJECT / QUANTITY / PERCENT / DATE spans, overlaps resolved (longest first, then PROJECT > QUANTITY > PERCENT > DATE)."""
    cand: list[dict] = []
    proj = cfg["enrich"]["projects"]
    for m in _project_re(tuple((k, tuple(v)) for k, v in proj.items())).finditer(text):
        cand.append({"label": "PROJECT", "start": m.start(), "end": m.end(), "text": m.group(0),
                     "norm": canonical(m.group(0), "PROJECT", cfg)})
    for m in _QTY.finditer(text):
        e = _quantity(m)
        e.update(start=m.start(), end=m.end(), text=m.group(0), norm=f"{_num(e['norm_value'])} {e['norm_unit']}")
        cand.append(e)
    for m in _PCT.finditer(text):
        v = float(m.group("num").replace(",", "").replace(" ", "").replace("\u00a0", "").replace("\u202f", ""))
        cand.append({"label": "PERCENT", "start": m.start(), "end": m.end(), "text": m.group(0), "value": v, "unit": "%",
                     "norm": f"{_num(v)}%"})
    for rx in _DATES:
        for m in rx.finditer(text):
            cand.append({"label": "DATE", "start": m.start(), "end": m.end(), "text": m.group(0), "norm": _date_norm(m)})
    cand.sort(key=lambda e: (-(e["end"] - e["start"]), _PRIORITY[e["label"]], e["start"]))
    kept: list[dict] = []
    for e in cand:
        if all(e["end"] <= k["start"] or e["start"] >= k["end"] for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: e["start"])


# ---------- model post-processing (pure) ----------
def snap(text: str, s: int, e: int) -> tuple[int, int]:
    """Grow a span to whole words, then trim punctuation and a possessive 's."""
    while s > 0 and (text[s - 1].isalnum() or text[s - 1] == "_"):
        s -= 1
    while e < len(text) and (text[e].isalnum() or text[e] == "_"):
        e += 1
    while s < e and text[s] in _STRIP:
        s += 1
    while e > s and text[e - 1] in _STRIP:
        e -= 1
    if e - s > 2 and text[e - 2] in _APOS and text[e - 1] == "s":
        e -= 2
    return s, e


def postprocess(text: str, spans: list[dict], cfg: dict, min_score: float | None = None) -> list[dict]:
    """Raw model spans [{entity_group, score, start, end}] -> entities, with rule spans overriding overlaps only."""
    nc = cfg["enrich"]["ner"]
    ms = nc["min_score"] if min_score is None else min_score
    deny = {d.lower() for d in nc.get("stop_entities", [])}
    ents: list[dict] = []
    for sp in spans:
        lab = nc["label_map"].get(sp["entity_group"])
        if lab is None or float(sp["score"]) < ms:
            continue
        s, e = snap(text, int(sp["start"]), int(sp["end"]))
        t = text[s:e]
        lab = nc.get("label_overrides", {}).get(fold(t), lab)
        if len(t) < nc["min_chars"] or not re.search(r"[A-Za-z]", t) or t.lower() in deny or t.islower():
            continue
        ents.append({"text": t, "label": lab, "start": s, "end": e, "norm": canonical(t, lab, cfg),
                     "score": round(float(sp["score"]), 3)})
    ents.sort(key=lambda x: (x["start"], -(x["end"] - x["start"]), -x["score"]))
    dedup: list[dict] = []
    for e in ents:  # overlapping model spans (after snapping): keep the first / best
        if not dedup or e["start"] >= dedup[-1]["end"]:
            dedup.append(e)
    rules = rule_entities(text, cfg)
    keep = [e for e in dedup if all(e["end"] <= r["start"] or e["start"] >= r["end"] for r in rules)]
    return sorted(keep + rules, key=lambda e: (e["start"], e["end"]))


def model_spans(texts: list[str], cfg: dict) -> list[list[dict]]:
    from ..models import get_ner
    if not texts:
        return []
    return get_ner(cfg["models"]["ner"])(texts, batch_size=cfg["enrich"]["ner"]["batch_size"])


def extract(texts: list[str], cfg: dict, spans: list[list[dict]] | None = None) -> list[list[dict]]:
    spans = model_spans(texts, cfg) if spans is None else spans
    return [postprocess(t, s, cfg) for t, s in zip(texts, spans)]


# ---------- CSV chunks: derived at read time, never stored ----------
def csv_entities(chunk: dict, doc: dict, cfg: dict) -> list[dict]:
    cc = cfg["enrich"]["csv_entities"]
    group = (chunk.get("meta") or {}).get("group", "")
    ents: list[dict] = []
    if "=" in group:
        key, val = group.split("=", 1)
        cols = [str(c).lower() for c in (doc.get("meta") or {}).get("columns", [])]
        if key in cc["gpe_keys"]:
            lab = "GPE"
        elif key == cc["entity_key"]:
            lab = "GPE" if "code" in cols else "TECHNOLOGY"
        else:
            lab = None
        if lab and val.strip():
            ents.append({"text": val.strip(), "label": lab, "norm": canonical(val.strip(), lab, cfg)})
    if chunk.get("period"):
        ents.append({"text": chunk["period"], "label": "DATE", "norm": chunk["period"]})
    return ents


def entities_of(chunk: dict, doc: dict, cfg: dict) -> list[dict]:
    """Entities of one raw store chunk record: stored ones for text docs, metadata-derived for CSV/JSON row chunks."""
    return csv_entities(chunk, doc, cfg) if doc["fmt"] in ("csv", "json") else chunk.get("entities", [])


def rules_hash(cfg: dict) -> str:
    """Changes whenever the NER model, any NER-relevant config or the rule code version changes."""
    ec = cfg["enrich"]
    blob = json.dumps({"v": NER_RULES_VERSION, "model": cfg["models"]["ner"], "ner": ec["ner"],
                       "projects": ec["projects"], "aliases": ec["aliases"]}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


# ---------- dev-sample evaluation ----------
def _key(e: dict) -> tuple[str, str]:
    return fold(e["text"]), e["label"]


def evaluate(cfg: dict, path: str | Path = "data/labels/ner_dev.jsonl", cutoffs=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
             out_dir: str | Path = "reports/results") -> dict:
    """Precision/recall/F1 of ORG, GPE, PER and PROJECT mentions on a small hand-annotated, non-test sample.
    Matching is per chunk on (folded text, label), as sets."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    store_chunks = {}
    for line in open(Path(cfg["paths"]["index"]) / "store.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["type"] == "chunk" and r["chunk_id"] in {x["chunk_id"] for x in rows}:
            store_chunks[r["chunk_id"]] = r["text"]
    texts = [store_chunks[r["chunk_id"]] for r in rows]
    spans = model_spans(texts, cfg)
    labels = ("ORG", "GPE", "PER", "PROJECT")
    res = {"n_chunks": len(rows), "n_gold": sum(len(r["entities"]) for r in rows), "labels": labels, "cutoffs": {}}
    for c in cutoffs:
        tp = fp = fn = 0
        per = {l: [0, 0, 0] for l in labels}
        for r, t, sp in zip(rows, texts, spans):
            gold = {(fold(x[0]), x[1]) for x in r["entities"] if x[1] in labels}
            pred = {_key(e) for e in postprocess(t, sp, cfg, min_score=c) if e["label"] in labels}
            for lab in labels:
                g = {k for k in gold if k[1] == lab}
                p = {k for k in pred if k[1] == lab}
                per[lab][0] += len(g & p); per[lab][1] += len(p - g); per[lab][2] += len(g - p)
            tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        res["cutoffs"][str(c)] = {"precision": round(prec, 3), "recall": round(rec, 3),
                                  "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
                                  "tp": tp, "fp": fp, "fn": fn,
                                  "per_label_tp_fp_fn": {l: v for l, v in per.items()}}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ner_dev.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main(argv=None):
    from ..ingest.build import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--path", default="data/labels/ner_dev.jsonl")
    a = ap.parse_args(argv)
    if a.eval:
        res = evaluate(load_config(a.config), a.path)
        print(f"{res['n_chunks']} chunks, {res['n_gold']} gold mentions (small sample: a sanity check, not a benchmark)")
        for c, v in res["cutoffs"].items():
            print(f"min_score {c:>5}: P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}  (tp {v['tp']} fp {v['fp']} fn {v['fn']})")


if __name__ == "__main__":
    main()
