"""Checks for the T10 drafts before the author reviews them (nothing is merged into eval/ here).

1. Every evidence quote is found verbatim in its raw document (scripts/validate_eval.check_evidence, strict).
2. The merged files (eval/ + drafts) would pass scripts/validate_eval.validate: split-by-document rule, >=5 per label per
   split, duplicates, test/dev near-duplicates (DEV_RANGE is widened in-process only to see the other checks).
3. T07 overlap (nlu.overlap): new dev questions vs eval/test.jsonl questions and vs data/train/intent.jsonl, lexical
   (Jaccard / trigram) + MiniLM cosine flag. eval/test.jsonl is read in-process only; output is ids and scores, never text.
"""
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("validate_eval", ROOT / "scripts" / "validate_eval.py")
ve = importlib.util.module_from_spec(spec); spec.loader.exec_module(ve)

def rows(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

dq, dc = rows(HERE / "dev_queries_draft.jsonl"), rows(HERE / "verifier_claims_dev_draft.jsonl")
for r in dq: r.pop("draft_id", None)

# 1 + 2: merged validation in a temp root whose data/ points at the real files
tmp = Path(tempfile.mkdtemp())
(tmp / "eval").mkdir()
for name, extra in (("dev", dq), ("verifier_claims", dc)):
    base = (ROOT / "eval" / f"{name}.jsonl").read_text(encoding="utf-8")
    (tmp / "eval" / f"{name}.jsonl").write_text(base + "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in extra), encoding="utf-8")
shutil.copy(ROOT / "eval" / "test.jsonl", tmp / "eval" / "test.jsonl")   # read only by the validator's own checks
orig = ve.check_evidence
ve.check_evidence = lambda ev, w, s, root, *a, **k: orig(ev, w, s, ROOT, *a, **k)   # raw docs from the real repo
ve.DEV_RANGE = (10, 60)
(tmp / "data").mkdir()
shutil.copy(ROOT / "data" / "sources.csv", tmp / "data" / "sources.csv")
shutil.copytree(ROOT / "data" / "raw", tmp / "data" / "raw")
errs, warns, stats = ve.validate(root=tmp, strict=True)
shutil.rmtree(tmp)
print("validator (merged, strict):", json.dumps({k: stats[k] for k in ("dev", "claims", "claims_by_label", "claims_by_split")}))
for w in warns: print("WARN ", w)
for e in errs: print("ERROR", e)

# 3: T07 overlap
from nlpinv.ingest.build import load_config
from nlpinv.nlu import overlap as ov
cfg = load_config(str(ROOT / "config.yaml"))
stop = set(cfg["retrieval"]["bm25"]["stopword_list"])
oc = cfg["nlu"]["overlap"]
new = [{"id": r["id"], "text": r["question"], "set": "dev_new"} for r in dq]
test = [{"id": r["id"], "text": r["question"], "set": "test"} for r in ov.read_jsonl(ROOT / "eval" / "test.jsonl")]
train = [{"id": r["id"], "text": r["text"], "set": "train"} for r in ov.read_jsonl(ROOT / cfg["nlu"]["intent"]["train"])]
old_dev = [{"id": r["id"], "text": r["question"], "set": "dev_old"} for r in ov.read_jsonl(ROOT / "eval" / "dev.jsonl")]
res = {}
for name, refs in (("test", test), ("train", train), ("dev_old", old_dev)):
    hits = ov.check(new, refs, stop, oc["jaccard"], oc["trigram_containment"])
    flags, top = ov.embed_flags(new, refs, cfg["models"]["embedding"], oc["embed_cosine"])
    res[name] = {"n_refs": len(refs), "lexical_fail": [(h["query_id"], h["ref_id"], h["reasons"], h["jaccard"], h["trigram"]) for h in hits],
                 "cosine_flags": [(f["query_id"], f["ref_id"], f["cosine"]) for f in flags], "max_cosine": round(top, 4)}
    print(f"overlap vs {name} ({len(refs)}): lexical fails {res[name]['lexical_fail']}; cosine>={oc['embed_cosine']} {res[name]['cosine_flags']}; max cosine {res[name]['max_cosine']}")
(HERE / "check_drafts_result.json").write_text(json.dumps({"validator_errors": errs, "validator_warnings": warns, "overlap": res}, indent=1), encoding="utf-8")
