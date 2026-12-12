# BM25 in this project (`src/nlpinv/retrieval/bm25.py`)

BM25 ranks chunks by how well their words match the query words, in three steps: count the word, down-weight common words, and stop long chunks from winning just by being long. The implementation uses numpy and the standard library only.

## Formula

For a query *q* and a chunk *d*:

$$
\text{score}(q,d)=\sum_{t\in q}\ \text{IDF}(t)\cdot\frac{tf(t,d)\,(k_1+1)}{tf(t,d)+k_1\left(1-b+b\,\frac{|d|}{\text{avgdl}}\right)}
\qquad
\text{IDF}(t)=\ln\!\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right)
$$

| Symbol | Meaning |
|---|---|
| *tf(t,d)* | occurrences of term *t* in chunk *d* |
| *\|d\|*, avgdl | length of *d* in tokens; mean length over the indexed chunks |
| *N*, *n_t* | number of indexed chunks; number containing *t* |
| *k1* (1.5) | term-frequency saturation |
| *b* (0.75) | length normalisation |

Each distinct query term counts once. Terms that are not in the index add nothing.

## The three ideas

- **IDF (rarity).** A term in few chunks says more than a term in many. With *N* = 100,000, "Hornsea" (*n* = 50) gets IDF ≈ 7.6, while a word in 50,000 chunks gets ≈ 0.69. The "+1" inside the logarithm keeps IDF positive even for a term that appears in more than half of the chunks (the plain textbook form turns negative there).
- **Saturation (k1).** The tf part, *tf(k1+1)/(tf+k1)*, rises steeply at first and then flattens towards *k1+1*. With *k1* = 1.5 a term seen 2 times scores 1.43× a term seen once, and 10 times scores only 2.17× (limit 2.5×). So repeating a word does not make a chunk arbitrarily relevant. *k1* = 0 would reduce this to "does the term occur at all".
- **Length normalisation (b).** The denominator holds *k1(1−b+b|d|/avgdl)*. A chunk twice the average length makes the denominator larger, so the same *tf* scores less (long chunks mention more words by chance). *b* = 0 switches this off, *b* = 1 applies it fully.

## Worked example (checked in `tests/test_retrieval.py::test_bm25_score_matches_hand_computation`)

Chunks: d1 = "wind turbine wind farm" (|d| = 4), d2 = "solar farm" (2), d3 = "grid cable" (2). Query "wind": *N* = 3, *n* = 1, avgdl = 8/3, *tf* = 2 in d1.

IDF = ln(1 + 2.5/1.5) = 0.981; the tf part = 2 × 2.5 / (2 + 1.5 × (0.25 + 0.75 × 4 / (8/3))) = 5 / 4.0625 = 1.231; score(d1) = 0.981 × 1.231 = **1.207**, d2 and d3 score 0.

## Implementation notes

- Tokens: lowercase, diacritics folded (Ørsted = Orsted), numbers like `4,885` and `1.5` kept whole, a short English stopword list dropped (`retrieval.bm25.stopwords`).
- Inverted index: term → parallel arrays of chunk slot and *tf*. Adding appends postings. Removing updates *N*, *n_t* and avgdl immediately and marks the slot dead; `compact()` reclaims dead slots. An incrementally updated index scores identically to a fresh build (tested).
- *k1* and *b* come from `config.yaml` at query time, so tuning them needs no rebuild.
- Chunks of exact-duplicate documents (`duplicate_of`) are not indexed, so they do not inflate *n_t* or count as a second source.
