"""Render the T10 drafts as a review sheet (REVIEW.md) for the author."""
import json
from pathlib import Path
HERE = Path(__file__).parent
rows = lambda p: [json.loads(l) for l in (HERE / p).read_text(encoding="utf-8").splitlines() if l.strip()]
Q, C = rows("dev_queries_draft.jsonl"), rows("verifier_claims_dev_draft.jsonl")
chk = json.loads((HERE / "check_drafts_result.json").read_text(encoding="utf-8"))
dropped = json.loads((HERE / "dropped.json").read_text(encoding="utf-8"))
out = ["# T10 drafts for author review (AI-drafted, NOT verified)", "",
       "Tick `[x]` to accept, or write a correction. Nothing here is in `eval/` yet.", "",
       f"Automatic checks (`check_drafts.py`): validator on eval/ + drafts merged, strict: {len(chk['validator_errors'])} errors "
       f"(DEV_RANGE widened in-process: dev.jsonl would hold 42 queries, the validator allows 10-25). "
       f"T07 overlap of the new questions vs eval/test.jsonl, data/train/intent.jsonl: 0 lexical fails, 0 cosine flags "
       f"(max cosine {chk['overlap']['test']['max_cosine']} vs test, {chk['overlap']['train']['max_cosine']} vs train). "
       f"Vs the old dev questions: {chk['overlap']['dev_old']['lexical_fail']} (same doc, different field; kept).", "",
       f"Dropped after the overlap check (draft ids, before renumbering): {dropped}", "",
       f"## A. New dev queries ({sum(r['answerable'] for r in Q)} answerable, {sum(not r['answerable'] for r in Q)} missing)", ""]
for r in Q:
    out.append(f"- [ ] **{r['id']}** `{r['type']}` {r['question']}")
    out.append(f"  - answer: {r['answer']}")
    for e in r["evidence"]:
        out.append(f"  - evidence: {e}")
    if r["notes"]:
        out.append(f"  - notes: {r['notes']}")
out += ["", f"## B. New dev verifier claims ({len(C)}: " + ", ".join(f"{l} {sum(c['label']==l for c in C)}" for l in ("supported", "unsupported", "contradicted")) + ")", ""]
for c in C:
    out.append(f"- [ ] **{c['id']}** `{c['label']}` {c['claim']}")
    for e in c["evidence_chunk_ids"]:
        out.append(f"  - evidence: {e}")
    if c["notes"]:
        out.append(f"  - notes: {c['notes']}")
(HERE / "REVIEW.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("ok")
