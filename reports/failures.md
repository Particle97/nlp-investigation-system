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

Frozen config hash cb7a9935e1d477ed (top_k 3, max_context_tokens 4096, Qwen2.5-1.5B, tau 0.7); test = 54 queries, 49
answerable, 5 unanswerable. Per-query records: `reports/results/eval_test_runs_llm.jsonl`, `eval_test_per_query.csv`;
retrieval per query in `eval_test.json` (strategy routed_multihop = the full system's evidence). Nothing was changed after
the run; the verifier verdicts quoted for t003 / t022 / t044 were re-computed once with the frozen verifier on the cited
chunk as a diagnostic (same labels as in the run; no score or file changed).

### Overview (full system, 1.5B)
- All 5 unanswerable queries abstained (abstain recall 1.00, but on 5 queries only).
- **13 of 49 answerable queries abstained** (false-abstention rate 0.265): in 6 of them a gold chunk was among the 3 chunks
  shown (t001, t003, t022, t026, t028, t034: generation / verification / coverage lost a retrievable answer); in 7 no gold
  chunk was retrieved in the top 3 (t007, t012, t016, t020, t023, t037, t040).
- **12 of the 36 answered queries contain none of the reference figures**; in 9 of the 12 no gold chunk was in the top 3.
- By type, gold-figure recall is lowest for conflict (0.19), temporal (0.20) and multihop (0.24) questions, which are also
  the types with the lowest Recall@3 (0.14, 0.33, 0.30).

### B1. top-k 3 (chosen on dev) is too shallow on test — retrieval depth
- Full-system retrieval Recall@3 0.449 vs Recall@8 0.622 (`eval_test.md`). For **10 of the 49 answerable queries a gold
  chunk is at rank 4-8 but none in the top 3**: with the dev-chosen top_k 3 it is not among the chunks of the first round (only a coverage-triggered retry round adds chunks). On dev, k3+4k and
  k8+4k tied on abstention BA (0.847); the tie went to k3 for lower memory / latency (author's rule). On test this choice
  cost recall; it is reported as it is (no re-run with k=8 on test).
- Example **t005** "How many acres did the six leases BOEM sold in the New York Bight in February 2022 total?" (gold
  488,000 acres, H04): Recall@3 0, Recall@8 1.0. The 3 chunks shown were P01 lease-sale chunks; the answer "totaled $4.37
  billion" is a true figure for the same sale (the price, not the area) and was verified as supported. The answer-type
  aspect ("count") and the term "acres" stayed uncovered, but 5 of 7 aspects (names, year) were covered: coverage 0.71 >=
  tau 0.7, so a supported answer to a different question was given.

### B2. Correct, cited answers rejected by the verifier -> false abstention
- **t003** "How many turbines does the South Fork Wind project consist of, according to EIA's July 2024 article?" The
  model answered "According to the EIA's July 2024 article, the South Fork Wind project consists of 12 turbines [H03#1]"
  — correct, and H03#1 is the gold chunk. Numbers matched (12 turbines, July 2024), but name grounding failed on
  "EIA" and "July" (the chunk does not name its publisher) and NLI entailment was 0.00 (contradiction 0.56): unsupported,
  coverage 0, abstained. Cause: the model copies the question's source attribution into the claim, and the verifier
  checks the attribution against the chunk text.
- **t022** "What was the UK's total offshore wind capacity at the end of 2023 according to the IEA Wind UK country
  report?" Answer "... was 14.7 GW [P13#1]" — correct and gold. Numbers matched, no name missing, but NLI entailment 0.017:
  the evidence is a fact-sheet line ("Total (net) installed wind power capacity 30.1 GW Total offshore capacity 14.7 GW
  ...") without a sentence that says "the UK" or "end of 2023". Cause: NLI cannot entail from key-value fact-sheet text;
  the same weakness T10 saw for table rows.

### B3. Coverage term rule abstains on a fully supported answer
- **t026** "Which two companies make up the Diamond Transmission Partners consortium?" Two supported facts, both naming
  Mitsubishi Corporation and HICL Infrastructure plc (H12#1, gold) — the right answer. Coverage 0.667 < 0.7 because the
  rare question word "companies" does not occur in the facts or their premises ("consortium comprising ..."): abstained.
  Cause: the rare-term aspect needs the literal word; a paraphrase (companies -> the two company names) does not count.
  Same family as d037 on dev, in the opposite direction (there a literal match on "raised" over-covered).

### B4. Stock vs flow: a wrong figure verified as supported
- **t044** (conflict) "How much wind capacity was installed in Europe at the end of 2022?" (gold: 255 GW Europe vs 204 GW
  EU-27, a scope difference). Answer "At the end of 2022, the total installed wind capacity in Europe was 19.1 GW [P05#16]";
  P05#16 says "New wind installations in Europe totalled 19.1 GW in 2022". Numbers and year match and NLI entailment is
  0.93: supported. Cause: neither the numeric check (same value, same unit) nor NLI separates annual additions from
  cumulative capacity — the same blind spot as c051 ("first power" vs "fully commissioned") in the verifier test. Retrieval
  also missed both gold chunks in the top 3 (Recall@3 0, Recall@8 0.5), so the conflict could not be shown.

### B5. Multi-hop: half the evidence, invented second figure
- **t034** "... how much offshore wind capacity did the UK have at the end of 2024?" (gold ~15.9 GW = 14.7 GW end-2023 +
  1.2 GW added in 2024). Only the P13 half was among the 3 chunks shown (Recall@3 0.5, Recall@8 1.0). The model wrote "14.7
  GW at the end of 2024" (wrong year) and "reaching around 15.5 GW" (not in the evidence); the verifier marked both
  contradicted (correct) and the system abstained. Here the verifier worked as intended; the failure is retrieval depth (B1)
  plus a small model that does not do the addition itself (derived values are only computed from two *verified* figures).
- **t035** "Of the three US projects ... which does EIA expect online in fall 2025, and what is its capacity?" (gold
  Revolution Wind, 704 MW; needs P02 + H03): no gold chunk even in the top 8. The model answered "None of the three ... are
  expected online in fall 2025" (dropped: uncited / unsupported) and one near-empty supported line ("The report lists three
  US projects under construction:.") kept coverage at 0.83, so the system answered with no content. Causes: the bridge
  multi-hop question was detected but the LLM decomposer returned fewer than 2 sub-questions (trace: fallback
  no_decomposition), so only the whole question was searched and H03's "expected on line in the fall of 2025" was never
  retrieved; a supported but empty line covered the question's names.

### B6. Ablations and baselines that point at the same causes (`eval_test.md`)
- no_verifier answers 2 of the 5 unanswerable queries and its chunk-level citation precision falls (0.284 vs 0.324): the
  verifier is what makes the system abstain on unanswerable questions; its cost is the false abstentions in B2/B3.
- no_multihop is not worse than full on test (abstention BA 0.857 vs 0.867, gold-figure recall 0.304 vs 0.268, intervals
  overlap). Multi-hop retrieval itself is not worse (Recall@3 0.449 vs 0.418 single-shot routed: better on 2 queries, worse
  on none), so the answer-level difference is within noise: on test, multi-hop gives no measurable answer benefit.
- Qwen2.5-0.5B (same pipeline): abstention BA 0.735 vs 0.867, false abstention 0.531 vs 0.265, gold-figure recall 0.134 vs
  0.268.

## C. Seen in the T12 app (qualitative; unseen queries, not part of any metric)

Queries asked in the app on a sandbox copy of the data (`python -m nlpinv.app_sandbox`) on 2026-12-14. None of these
queries is in dev or test, and no result file or score was changed. Report §10 item 9.

### C1. Offshore question answered with all-wind and outlook figures (author's check)
- "How much offshore wind capacity did Europe install in 2023?" The *supported facts* section gave 18.3 GW [H07#2] and 21 GW
  [P05#78]. The 18.3 GW figure is Europe's new **wind** installations in 2023 (onshore + offshore), and 21 GW is an
  **outlook** figure. The correct answer, 3.8 GW of offshore capacity [P06#26], appeared only under *conflicting evidence*,
  labelled `scope`
  (offshore vs total). Cause: T09 compares the claims' qualifiers and sees that the segment differs, but the verifier
  checks the fact only against its cited chunk (number, unit, NLI, names/years). "18.3 GW of new wind capacity in 2023"
  is entailed by its chunk, and nothing checks it against the question's "offshore". This is the scope / stock-vs-flow
  blind spot of B4 (t044) and c051, seen on an unseen query.

### C2. Year-on-year figures labelled genuine (Claude's smoke test)
- "What was the world's total renewable power capacity at the end of 2023 and at the end of 2024?": the totals (P19#0
  vs P09#0) are correctly labelled `period`. Two other pairs from the same two IRENA editions (hydro/wind and solar
  totals) are labelled `genuine`, because their sentences do not name the year, and an unknown period never creates a
  difference (same cause as d012 in `results/contradictions_demo.md`). The uncertainty section says that a period
  difference is not excluded.

### C3. Transmission-link owner given as the wind farm operator (Claude's smoke test)
- "Who operates Hornsea 2 and what is its capacity?": "Hornsea 2 is operated by Diamond Transmission Partners …" [H12#1]
  passed with high entailment. The press release says the consortium will own and operate the *transmission link*. NLI
  accepts the shortened statement because the sentence connects Hornsea 2 and the operator.

### C4. Second ask of a two-part question dropped silently (Claude's smoke test)
- "What capacity did the Kestrel Bank Offshore Wind Farm reach, and who develops it?" (synthetic upload): the capacity
  was answered and cited. "Who develops it" was neither answered nor listed under missing information: coverage did not
  create an aspect for it.

### C5. A known genuine conflict not paired end-to-end (Claude's smoke test)
- "What capacity in MW do different sources give for Hornsea 2?" retrieves both P05#24 (1,386 MW) and P11#40 (1,386 GW),
  but question-guided pairing does not compare these two values. Compared directly in the Contradiction check tab, the
  pair is labelled genuine (unit-slip note).

