# App checklist (T12): runs for the open VERIFY items

Run these yourself, then tick the matching rows in `docs/VERIFY.md`. Each item says what you should see. The
"Claude smoke test" notes record what Claude saw on 2026-12-14 on a sandbox copy of the data. They are not your check.

**Rule: never upload into the real data.** The app always runs on a sandbox copy, so `data/raw` and `data/index` (what
the reported results were computed on) stay untouched. Run one heavy job at a time (app OR build OR fresh venv).

## Setup (once)
The simplest option is `python -m nlpinv.app_sandbox`, which copies the data, runs the app, and on Ctrl+C prints the hash check and deletes the copy. You can then skip the Setup and Finish commands below, except for §0 (build), which needs the copy to exist: run it with `--keep` and delete `data/app_sandbox` afterwards. The manual steps:
```powershell
.\.venv\Scripts\Activate.ps1
python -m nlpinv.app_support hash reports/results/app_check_hash_before.json        # main data, before
python -m nlpinv.app_support sandbox data/app_sandbox                               # copy raw + index + sources.csv
streamlit run app.py -- --config data/app_sandbox/config.yaml
```
The sidebar must show `index: data/app_sandbox/index`. The first load takes about 30 s.

## §0 Fresh-clone reproducibility
- [ ] **Index build runs with no errors.** Run `python -m nlpinv.ingest.build --config data/app_sandbox/config.yaml`
  (or the sidebar button "Run incremental build"). Expect `done in …: 0 new / 0 changed / 0 removed / 35 skipped`
  and no ERROR lines. To check the main data too, run `python -m nlpinv.ingest.build`, then run the hash check at the end:
  the build is incremental, so it should change nothing.
- The fresh-venv README run (install, build, pytest, app starts) is recorded in `docs/AI_USAGE.md` (T12 row).

## §UI 1. Upload a new PDF, which then becomes searchable
1. Tab **Compare strategies**, query `Kestrel Bank Offshore Wind Farm capacity`, Compare. No `X01#…` hit in any column.
2. Sidebar: upload `tests/fixtures/X01_synthetic_app_upload_test.pdf` (synthetic, fictional facts; any new PDF works),
   then **Ingest uploads**. The log shows `new: 1`, `skipped: 35`, and the header becomes 36 documents.
3. Compare again: `X01#0` now appears.
4. Tab **Answer**: `What capacity did the Kestrel Bank Offshore Wind Farm reach, and who develops it?`

*Claude smoke test:* before the upload, no X01 hit. After it, X01#0 was #1 in BM25, Graph and Adaptive and #3 in Hybrid
(Dense did not rank it in its top 3). The answer was "reached a capacity of 412 MW in 2024 [X01#0]" with entailment 0.99.
Known gap: "who develops it" was not answered and was **not** listed under Missing information (the coverage check missed
that aspect).

## §UI 2. Unseen query: inspect evidence, compare strategies side by side
- [ ] Tab **Answer**: `What was the world's total renewable power capacity at the end of 2023 and at the end of 2024?`
  (not in dev/test). Open the citations.
- [ ] Tab **Compare strategies** with the same query: BM25, Dense, Graph, Hybrid and Adaptive columns, with ★ on
  chunks found by 3+ strategies and the router's intent/weights above.

## §C 3 transformer tasks visibly used (intent, NER, NLI/contradiction)
Same query as above, tab **Trace**:
- [ ] **Intent**: "Router intent" and "Fine-tuned classifier (T07)" with the probability bars.
  *Smoke test: router temporal, fine-tuned temporal; year filter 2023/2024 in boost mode.*
- [ ] **NER**: "Entities in the evidence": expand P19#0, where figures/dates/orgs are highlighted with labels and a table
  below. Citations in the Answer tab also show the highlights (checkbox "highlight entities").
- [ ] **NLI**: the verifier table (`entail`, `contra` per claim), plus the NLI contradiction score on every finding in
  Conflicting evidence.
- Second query for the relational route: `Who operates Hornsea 2 and what is its capacity?`. *Smoke test: router
  relational (+exact), graph weight 1.125; fine-tuned classifier multihop, which triggers T08 detection.* Content error
  seen: "Hornsea 2 is operated by Diamond Transmission Partners" passed the verifier (0.99), but per H12 they own
  the transmission link, not the wind farm.

## §E Contradictions
- [ ] **A genuine contradiction is flagged as genuine.** Tab **Contradiction check**, enter
  `P05#24|1,386 MW ; P11#40|1,386 GW`, then Check. Expect 🔴 GENUINE, NLI contradiction 0.98, note "probably a unit slip
  in one source" (WindEurope 2022 gives Hornsea 2 as 1,386 MW; ENTSO-E 2024 writes 1,386 GW).
  *Honest note:* this compares two named claims, like the T09 demo (`contradiction_demo --pair`). None of the 10
  end-to-end queries Claude tried produced a correct `genuine` label. "What capacity in MW do different sources give for
  Hornsea 2?" retrieves both chunks, but T09 does not pair the two values.
- [ ] **A 2023 vs 2024 period difference is NOT flagged as genuine.** Tab **Answer**, the global renewable capacity query
  above: under Conflicting evidence, `⚪ period · 3 870 GW vs 4 448 GW · periods differ: end of 2023 vs end of 2024`.
  The same check in pair mode: `P19#0|3 870 GW ; P09#0|4 448 GW` gives ⚪ period.
  *Known failure in the same answer:* two P19#0/P09#0 pairs (hydro/wind 1 268 vs 1 283 GW; solar 1 419 vs 1 865 GW)
  are labelled GENUINE although they are 2023 vs 2024 figures whose sentences do not name the year. Uncertainty
  says "a period difference is not excluded" for them. This is the same cause as the d012 failure in
  `reports/results/contradictions_demo.md`.
- [ ] **5 separate sections, and citations open to the right text.** Answer tab: sections 1–5 are separate headings. Click
  `P19#0` under the first supported fact. The popover shows "At the end of 2023, global renewable power capacity amounted
  to 3 870 GW" with doc P19 metadata. `P09#0` shows the 4 448 GW sentence. Tab **Documents** → "Open a chunk by id" does
  the same for any id.

## Finish: prove the main data is unchanged
Stop the app (Ctrl+C), then:
```powershell
python -m nlpinv.app_support hash reports/results/app_check_hash_after.json
python -m nlpinv.app_support compare reports/results/app_check_hash_before.json reports/results/app_check_hash_after.json
Remove-Item -Recurse -Force data/app_sandbox
```
`"unchanged": true` and equal digests are required. *Claude's smoke test:* `reports/results/app_smoke_hash_compare.json`,
digest `97c5dd0c…` before and after over 69 files, 0 changed / missing / added.
