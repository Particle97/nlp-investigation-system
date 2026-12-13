# Verifier on the TEST split of eval/verifier_claims.jsonl (run once, frozen config)

Primary setting: **chunk** (evidence = the chunk(s) holding each quote); the quote setting is reported too. Premise context (previous sentences): 1. Quotes not located in a chunk: ['c059', 'c060'].

## Setting: chunk (primary)

Split `test`: 30 claims {'supported': 10, 'unsupported': 10, 'contradicted': 10}.

| system | macro-F1 | accuracy | supported P / R / F1 | unsupported F1 | contradicted F1 | supported-vs-not P / R / F1 |
|---|---|---|---|---|---|---|
| nli_raw_argmax | 0.65 [0.44, 0.81] | 0.67 [0.50, 0.83] | 0.75 / 0.60 / 0.67 | 0.71 | 0.57 | 0.75 / 0.60 / 0.67 |
| nli_norm_argmax | 0.65 [0.45, 0.80] | 0.67 [0.50, 0.83] | 0.75 / 0.60 / 0.67 | 0.74 | 0.53 | 0.75 / 0.60 / 0.67 |
| nli_norm_tuned | 0.71 [0.53, 0.87] | 0.73 [0.57, 0.87] | 0.80 / 0.80 / 0.80 | 0.80 | 0.53 | 0.80 / 0.80 / 0.80 |
| full | 0.66 [0.48, 0.82] | 0.67 [0.50, 0.83] | 0.80 / 0.80 / 0.80 | 0.70 | 0.47 | 0.80 / 0.80 / 0.80 |
| full_minus_numeric | 0.71 [0.53, 0.87] | 0.73 [0.57, 0.87] | 0.80 / 0.80 / 0.80 | 0.80 | 0.53 | 0.80 / 0.80 / 0.80 |
| full_minus_grounding | 0.66 [0.48, 0.82] | 0.67 [0.50, 0.83] | 0.80 / 0.80 / 0.80 | 0.70 | 0.47 | 0.80 / 0.80 / 0.80 |
| llm_selfcheck_1.5B | 0.36 [0.22, 0.48] | 0.47 [0.30, 0.63] | 0.43 / 1.00 / 0.61 | 0.47 | 0.00 | 0.43 / 1.00 / 0.61 |
| llm_selfcheck_0.5B | 0.32 [0.18, 0.45] | 0.43 [0.27, 0.60] | 0.40 / 1.00 / 0.57 | 0.00 | 0.40 | 0.40 / 1.00 / 0.57 |

LLM self-check seconds per claim: {'1.5B': 0.39, '0.5B': 0.196}

## Setting: quote

Split `test`: 30 claims {'supported': 10, 'unsupported': 10, 'contradicted': 10}.

| system | macro-F1 | accuracy | supported P / R / F1 | unsupported F1 | contradicted F1 | supported-vs-not P / R / F1 |
|---|---|---|---|---|---|---|
| nli_raw_argmax | 0.80 [0.62, 0.93] | 0.80 [0.63, 0.93] | 1.00 / 0.70 / 0.82 | 0.80 | 0.78 | 1.00 / 0.70 / 0.82 |
| nli_norm_argmax | 0.77 [0.60, 0.90] | 0.77 [0.60, 0.90] | 1.00 / 0.70 / 0.82 | 0.75 | 0.74 | 1.00 / 0.70 / 0.82 |
| nli_norm_tuned | 0.71 [0.52, 0.85] | 0.70 [0.53, 0.87] | 1.00 / 0.70 / 0.82 | 0.64 | 0.67 | 1.00 / 0.70 / 0.82 |
| full | 0.74 [0.56, 0.88] | 0.73 [0.57, 0.90] | 1.00 / 0.60 / 0.75 | 0.72 | 0.74 | 1.00 / 0.60 / 0.75 |
| full_minus_numeric | 0.68 [0.49, 0.83] | 0.67 [0.50, 0.83] | 1.00 / 0.60 / 0.75 | 0.61 | 0.67 | 1.00 / 0.60 / 0.75 |
| full_minus_grounding | 0.74 [0.56, 0.88] | 0.73 [0.57, 0.90] | 1.00 / 0.60 / 0.75 | 0.72 | 0.74 | 1.00 / 0.60 / 0.75 |
| llm_selfcheck_1.5B | 0.53 [0.33, 0.70] | 0.57 [0.40, 0.73] | 0.53 / 1.00 / 0.69 | 0.44 | 0.46 | 0.53 / 1.00 / 0.69 |
| llm_selfcheck_0.5B | 0.23 [0.12, 0.36] | 0.37 [0.20, 0.53] | 0.36 / 1.00 / 0.53 | 0.00 | 0.17 | 0.36 / 1.00 / 0.53 |

LLM self-check seconds per claim: {'1.5B': 0.324, '0.5B': 0.19}
