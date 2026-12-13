# Shared number parser (T10): T04–T09 dev results before / after

**Change.** One parser, `src/nlpinv/numbers.py`, used by T04 NER rules and the T10 verifier. It reads power, energy, %,
percentage points, currency (£/$/€, GBP/USD/EUR, million/billion/bn; "m" = million only right after a currency, else metres),
prices (CUR/MWh, CUR/MW, cents/kWh), length, area, voltage and counts with a configured noun. Word lists are in `config.yaml`
(`numbers.*`); NER stores the kinds in `enrich.ner.quantity_kinds` (bare numbers are never stored). Before the parser, NER
stored only power, energy and percent.

**Protocol.** Both runs use the same inputs: eval/dev.jsonl as extended for T10 (42 queries), the same raw data and indexes. "Before" =
the code at commit 77328dc on the enrichment built by it (store snapshot); "after" = the new code on a full re-enrichment
(`python -m nlpinv.ingest.build`, 3,323 text chunks re-enriched). Files: `*_pre_numparser.json` vs `*_numparser.json`;
leaf diff by `scripts/diff_results.py` (timings ignored); entity/relation diff by `scripts/compare_enrichment.py` →
`enrichment_numparser_diff.json`. The committed result files from earlier tickets (made on the 16-query dev set) are left
as they were.

## Enrichment (store.jsonl)

| | before | after |
|---|---|---|
| QUANTITY spans | 3,201 (power 3,100, energy 101) | 5,044 (power 3,100, energy 101, price 653, currency 576, count 276, length 167, voltage 131, area 30, pp 10) |
| PERCENT / DATE / ORG / GPE / PER / PROJECT | 2,701 / 10,158 / 7,370 / 10,529 / 1,612 / 786 | identical (same spans) |
| relation triples | 120 | identical (same triples) |

Every span and triple that existed before is unchanged; only new QUANTITY kinds were added. The first rebuild did **not** meet
this, and three bugs were fixed before the run reported here (each has a regression test in `tests/test_numbers.py`):
1. A year before a currency ("2022 USD", "2023$/MWh", "2023 USD/kW": a price base) was read as an amount: 34 DATE spans lost.
   Rule: a plain year right before a currency is never an amount.
2. "USD 42.3kW" (IRENA table rows) became a USD amount: 7 power/energy values lost. Rule: a number followed by a power/energy
   unit is never a currency amount (and the regex may not stop inside a number).
3. "Ocean Wind 1 and **2 projects** in New Jersey": the new count span sat between the project and the place, and the relation
   rules treat any QUANTITY in between as a blocker, so the correct triple *Ocean Wind 1 located_in New Jersey* was lost
   (2 chunks). Rule: only power/energy values block adjacency, as before (`REL_VERSION` 6).
Also: PROJECT names now win any overlap in NER rules (so "Hornsea 2 wind farm" is never the count "2 wind farm"), and T09
compares two figures only if both kind **and** base unit agree (GBP vs USD, turbines vs projects are incomparable).

## Results

| ticket | result file | before → after | why |
|---|---|---|---|
| T04 NER | ner_dev | no change | the dev sample scores ORG/GPE/PER/PROJECT; none of their spans changed |
| T04 relations | relations_dev | no change in triples or precision (rel_version 5 → 6 only) | same 120 triples |
| T05/T06 retrieval | router_vs_baselines_dev | no change (0 differing values) | retrievers do not read QUANTITY spans; graph nodes and triples unchanged |
| T08 multi-hop | multihop_dev | retrieval, decomposition, fallback and coverage verdicts unchanged; only the read-only evidence tables list more values (691 leaves, all under `evidence_table[*].values`) | tables show the first `multihop.table.max_values` numbers per chunk, now including currency/price/count values |
| T09 accuracy | contradictions_dev | 5-way accuracy 0.95 → 0.95, every predicted label identical; one reported NLI contradiction score (never used to decide) cp18 0.022 → 0.019 | T09 feeds NLI sentences with quantities rewritten in base units; "52 £/MWh" (cp18) is now rewritten too. Counts ("95 contracts") are left as written (T10 change to `normalize.py`; the first run had rewritten them and moved cp20 0.807 → 0.676, now back to 0.807) |
| T09 ablations, demo | contradictions_ablations, contradictions_demo | no change | — |

T07 (intent, NLI) does not read entities and was not rerun. Doc-type classification (T04) does not read entities either.
