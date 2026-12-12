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
