# Evaluation data (T02)

Validate with `python scripts/validate_eval.py` (default: fresh clone, restrictive-licence docs may be absent and their quotes are skipped with a warning) or `python scripts/validate_eval.py --strict` (all 35 source files required, every quote must match verbatim). `--no-quotes` skips the slow quote check. `pytest tests/test_eval.py` runs the fast checks.

## Queries: `test.jsonl` and `dev.jsonl`

JSONL, one query per line. `test.jsonl` (>=50) is **test-only**: never tune, train or pick thresholds on it. `dev.jsonl` (~15, different questions) is for tuning.

```json
{"id":"t001","type":"exact|semantic|temporal|relational|multihop|conflict|missing","question":"...","answer":"...","evidence":["P02 :: verbatim quote"],"answerable":true,"notes":""}
```

- `id`: `tNNN` for test, `dNNN` for dev; unique across both files.
- `answer`: the reference answer. Every reference answer was checked by the author against the source text.
- `evidence`: list of strings, `"DOC_ID :: exact quote from that document"` (checked verbatim against `data/raw/`; whitespace, case and line-break hyphens are ignored) or `"DOC_ID#chunk"` (chunk reference, usable after T03; not text-checked). `multihop` and `conflict` queries must cite >=2 distinct documents.
- `answerable`: `false` only for type `missing`, which must have empty `evidence`. The `notes` field of a `missing` query records the search terms used to confirm the fact is absent.
- `notes`: free text (derived-answer arithmetic, scope remarks, absence checks).

## Verifier claims: `verifier_claims.jsonl` (for T10)

```json
{"id":"c001","claim":"...","evidence_chunk_ids":["H03 :: verbatim quote"],"label":"supported|unsupported|contradicted","split":"dev|test","notes":""}
```

- `id`: `cNNN`, unique.
- `evidence_chunk_ids`: same string format as query `evidence`. A claim may need more than one item (multi-chunk support); the label applies to the items **together**.
- `label` is relative to the given evidence only, **not** to what is true in the real world:
  - `supported`: the evidence entails the whole claim;
  - `unsupported`: the evidence is on topic but does not state the claim (or only part of it);
  - `contradicted`: the evidence states something incompatible with the claim.
- `split`: `dev` (tune verifier thresholds here) or `test` (report metrics here, never tune). The split is by **source document**: no document is cited by claims in both splits, so tuning cannot leak facts into the reported numbers. The validator enforces this, plus >=5 claims of each label per split.
- `notes`: free text (why the label holds, caveats such as cross-source inconsistencies).
- Near-duplicate claims are rejected only within the same label; minimal pairs with different labels (for example "12 turbines" vs "20 turbines") are intentional.
