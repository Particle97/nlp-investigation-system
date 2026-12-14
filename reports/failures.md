# Failure analysis (T11)

Two sources, kept apart: (A) the verifier's one-time test run from T10 (`reports/results/verifier.json`, freeze hash
6eea91199c83e21b), reported as it is: nothing was fixed or re-run after it; (B) the end-to-end test run of T11
(`reports/results/eval_test*.json`, one `--final-test` run on the frozen config). Every number cites its file.

## A. Verifier (T10 test split, 30 claims: 10 supported / 10 unsupported / 10 contradicted)

### A1. Dev -> test drop; the numeric check did not generalise
- Full verifier macro-F1, chunk setting (primary): dev 0.758 -> test 0.655 [95% CI 0.48, 0.82]; quote setting: dev 0.773 ->
  test 0.736 [0.56, 0.88] (`verifier_dev.md`, `verifier.md`). The dev scores lie inside the test intervals: the drop is
  consistent with noise on 30 claims, but no gain survived either.
- On test the numeric check gave no measurable benefit: chunk setting full 0.655 vs full_minus_numeric 0.711; quote setting
  0.736 vs 0.675 (`verifier.json`). The rules (number matching on normalised values, "a disagreeing number alone makes
  contradicted", `contradict_numeric: 0.0`) were tuned on 61 dev claims and did not generalise.
- Errors with a numeric mismatch in the chunk setting (`verifier.json`, per_claim):
  - **c012** "Hornsea 2 cost £4 billion" (gold unsupported) -> contradicted. The chunk holds other figures (165 turbines,
    89 km, 1320 MW) but no cost; the currency figure was marked *mismatched* instead of *absent*, and with
    contradict_numeric 0 a mismatch alone decides. full_minus_numeric: unsupported (correct).
  - **c057** "BOEM sold more acreage off California than the Carolinas in 2022" (gold unsupported) -> contradicted: the
    year 2022 is not in the chunk and was read as a mismatching date. full_minus_numeric: unsupported (correct).
  - **c058** "the 2022 New York Bight and Carolina Long Bay sales covered about 598,000 acres" (gold supported, a derived
    sum 488,000 + 110,091) -> contradicted: the year and the summed area are flagged as mismatches. Here the NLI-only
    variant is wrong too (contradiction 0.70 > its threshold 0.3): no component of the verifier adds figures, so a
    correct derived claim cannot be supported.
- Cause, in one line: the matcher treats "a number of the same kind that is not equal" as disagreement even when the
  evidence talks about a different quantity (cost vs capacity, a year the text never mentions); dev had too few such cases
  to expose it.

### A2. c059 / c060: quotes not located in any chunk (cause found; no score changed)
- Both claims cite P10 "...dropped 7% **year-on-year** in 2023, from USD 0.080/kWh to USD 0.075/kWh". The chunk that holds
  the sentence, **P10#123**, reads "dropped 7% **yearon-year**": T03 cleaning (`ingest/clean.py`, `_HYPHEN_BREAK`,
  `(\w)-\n(\w)` -> `\1\2`) re-joins words hyphenated at a PDF line break, and here the line broke at a real hyphen
  ("year-" / "on-year"), so the hyphen was deleted. `verifier_eval.locate` ignores punctuation but not a missing word
  boundary ("year on year" vs "yearon year"), so the quote matched no chunk. Checked: with "yearon-year" the quote is
  found in P10#123.
- Effect on the scores (left as they are): in the chunk setting both claims had no evidence and were labelled unsupported
  (c060 correct by luck, c059 wrong: gold contradicted). In the quote setting the quote text itself is the premise and
  c059 is contradicted correctly. The general weakness: dehyphenation cannot tell a soft line-break hyphen from a real one.

### A3. Weak contradiction detection
- Contradicted-class F1 of the full verifier: 0.47 (chunk setting), 0.74 (quote) (`verifier.md`). The two clearest misses
  have *high entailment* in the chunk setting:
  - **c051** "South Fork Wind was fully commissioned in November 2023": entail 0.90. The chunk says it began delivering
    power in November 2023 and was fully commissioned on 14 March 2024; the date in the claim is *present* in the chunk
    (matched), so the numeric check passes, and NLI does not separate "first power" from "fully commissioned".
  - **c056** "Most of the new UK offshore capacity in 2024 was in England": entail 0.86 against "Scotland accounted for
    nearly all of this additional capacity". NLI over the whole premise window misses the swapped region.
- Cause: a contradiction that swaps an event or an entity while keeping the numbers is invisible to the numeric check and
  is often scored as entailment by the small NLI cross-encoder (nli-deberta-v3-small) on long premises.

### A4. The test set is small
- 30 claims: every macro-F1 interval is about ±0.17 wide. Among the NLI-based systems (raw argmax 0.651, normalised
  argmax 0.647, tuned 0.711, full 0.655, chunk setting) all intervals overlap: **no difference between NLI systems is
  significant** (`verifier.md`).

### A5. What holds on held-out data
- Every NLI-based verifier beats the LLM self-check: chunk setting 0.647-0.711 vs 0.359 (1.5B) / 0.324 (0.5B); quote setting
  0.675-0.800 vs 0.532 / 0.231 (`verifier.md`). The self-check calls almost everything supported (supported recall 1.00,
  precision 0.43 / 0.40 in the chunk setting). The verifier's supported-vs-not precision is 0.80 (chunk) / 1.00 (quote).
  The gap is the largest effect in the verifier evaluation and it has the same sign for every NLI system, both settings and
  both LLM sizes; on 30 claims the 95% intervals still touch or overlap (chunk: self-check 1.5B [0.22, 0.48] vs full
  [0.48, 0.82]; quote: [0.33, 0.70] vs [0.56, 0.88]), so it is a consistent, not a formally significant, difference.

## A6. Coverage / abstention known on dev (T10, unchanged)
- **d037** (unanswerable, "How much revenue did the Crown Estate raise from the Celtic Sea ... round?") is answered with a
  true but irrelevant fact (capacity raised from 4 GW to 4.5 GW). The answer-type rule takes the longest cue: "how much"
  (amount) outranks "revenue" (currency), so a GW figure counts as the asked value; "raise" is covered by "raised" in
  another sense; only "Celtic Sea" stays uncovered, coverage 0.8 >= tau 0.7 (`generation_dev.md`, docs/tickets/T10.md).
- **Empty inferences section.** In the final configuration the inferences section is empty by policy: on dev, all 4
  inference moves of the final configuration (d006, none with a number) were wrong (labelled should_be_dropped; 0 of 4
  correct, `data/labels/t10_inference_labels.jsonl`). Claims without numbers are therefore supported (NLI) or dropped
  (`verification.policy.inferences_need_numbers: true`); claims with numbers need one prose sentence holding every
  figure. Derived values (differences between two verified figures) are the only inferences left.

## B. End-to-end test run (T11)

(filled from `reports/results/eval_test.json` after the one `--final-test` run)
