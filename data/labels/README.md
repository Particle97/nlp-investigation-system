# data/labels

Small hand-made label sets used to *develop* T04 (never `eval/test.jsonl`).

- `doc_types.csv` - `doc_id,doc_type,note` for all 35 docs (6 classes, see `enrich.doc_types` in `config.yaml`). Assigned by the
  author/assistant from titles, publishers and `data/sources.csv` notes, so accuracy against it is a dev-set sanity check.
  Used for kNN/centroid training and for leave-one-out evaluation (`python -m nlpinv.enrich.classify --eval`).
- `ner_dev.jsonl` - 30 non-CSV chunks (random, max 2 per doc, seed 4; chunks that contain a quote used as `eval/test.jsonl`
  evidence are excluded) with hand-annotated mentions `[text, label]`, label in ORG, GPE, PER, PROJECT. Annotated from the chunk
  text alone, before looking at any model output. Used to pick `enrich.ner.min_score` (`python -m nlpinv.enrich.ner --eval`).
  Guidelines: GPE = any place name (country, region, continent, state, city, sea); EU counts as ORG; facility/site names
  (e.g. plant names in tables) and inverted bibliography names ("Huffman, Jared") are not annotated; quantities, dates and
  percentages are rule-based and not part of this set. Matching is per chunk on case/punctuation/diacritic-folded text + label.
  30 chunks is far too small for a benchmark: treat the P/R as a sanity check.
- `conflict_pairs_dev.jsonl` - 20 claim pairs for the T09 difference-kind accuracy (`python -m nlpinv.eval.conflict_pairs`).
  Both sentences come from dev documents only (the documents cited by the dev split of `eval/verifier_claims.jsonl`, minus
  copies/excerpts of test documents); no chunk holds an `eval/test.jsonl` / verifier-test evidence quote and no sentence
  overlaps test text (`conflict_pairs check`: counts and pair ids only). Candidates: 7 from a classifier-free miner (same
  quantity kind + shared entity or similar wording, `mine`), 13 hand-picked to cover the rarer kinds (`via` field).
  Kind = `genuine | period | entity | scope | terminology | unclear` (`labelled_by`: `author_blind`, `author`, or
  `ai_drafted_author_verified`). The author labelled 9 pairs blind (before seeing the AI labels); the AI drafted all 20 from the
  two sentences only, before any classifier code existed; the author verified all. Both original labels, the AI's one-line
  reason and any revision (with its note) stay in each record; `conflict_pairs_author.csv` / `conflict_pairs_ai.csv` hold the raw
  first-round labels. Pairs the author saw before labelling (cp01) or labelled in discussion (cp13) are outside the agreement
  count. Agreement before revision: 9/9 (`conflict_pairs agree ... --exclude cp01,cp13`).
  Label definitions (judge from the two sentences and the documents' dates only; first rule that applies wins):
  - **terminology**: the same fact written differently (units: MW vs GW; rounding within the written precision; "almost"/"over"
    bounds; other names or abbreviations for the same thing).
  - **period**: the values refer to different times (year, report edition, forecast window). A sentence without a year is read
    as of its document's date.
  - **entity**: same time and measure, different subject of the same level (country vs country, project vs project).
  - **scope**: same time, but the subject or measure is narrower or wider, or qualified differently: a region nested in a
    larger one (EU / EU-27 inside Europe), onshore vs total, gross vs net, installed vs ordered, expected vs needed.
  - **genuine**: same subject, time and measure, yet the values disagree and nothing explains it.
  - **unclear**: the sentences do not let a reader decide.
  Definition clarified after the first agreement round: nested regions (EU, EU-27 inside Europe) are **scope**, not entity.
