# Verifier on the DEV split of eval/verifier_claims.jsonl (tuning data: a fit, not a held-out result)

Primary setting: **chunk** (evidence = the chunk(s) holding each quote); the quote setting is reported too. Premise context (previous sentences): 1. Quotes not located in a chunk: none.

## Setting: chunk (primary)

Split `dev`: 61 claims {'supported': 20, 'unsupported': 22, 'contradicted': 19}.

| system | macro-F1 | accuracy | supported P / R / F1 | unsupported F1 | contradicted F1 | supported-vs-not P / R / F1 |
|---|---|---|---|---|---|---|
| nli_raw_argmax | 0.52 | 0.52 | 0.80 / 0.40 / 0.53 | 0.55 | 0.47 | 0.80 / 0.40 / 0.53 |
| nli_norm_argmax | 0.57 | 0.57 | 0.75 / 0.45 / 0.56 | 0.60 | 0.53 | 0.75 / 0.45 / 0.56 |
| nli_norm_tuned | 0.71 | 0.72 | 0.81 / 0.85 / 0.83 | 0.72 | 0.58 | 0.81 / 0.85 / 0.83 |
| full | 0.76 | 0.75 | 0.89 / 0.80 / 0.84 | 0.71 | 0.72 | 0.89 / 0.80 / 0.84 |
| full_minus_numeric | 0.68 | 0.69 | 0.79 / 0.75 / 0.77 | 0.69 | 0.58 | 0.79 / 0.75 / 0.77 |
| full_minus_grounding | 0.79 | 0.79 | 0.90 / 0.90 / 0.90 | 0.74 | 0.72 | 0.90 / 0.90 / 0.90 |
| llm_selfcheck_1.5B | 0.31 | 0.41 | 0.43 / 1.00 / 0.60 | 0.23 | 0.10 | 0.43 / 1.00 / 0.60 |
| llm_selfcheck_0.5B | 0.30 | 0.41 | 0.40 / 1.00 / 0.57 | 0.00 | 0.33 | 0.40 / 1.00 / 0.57 |

Thresholds tuned on this split (grid in config verification.tuning):

- nli_norm_tuned: {'support': 0.55, 'contradict': 0.3, 'contradict_numeric': 1.01, 'dev_macro_f1': 0.71}
- full: {'support': 0.4, 'contradict': 0.95, 'contradict_numeric': 0.0, 'dev_macro_f1': 0.7576}
- full_minus_numeric: {'support': 0.55, 'contradict': 0.3, 'contradict_numeric': 1.01, 'dev_macro_f1': 0.6807}
- full_minus_grounding: {'support': 0.4, 'contradict': 0.95, 'contradict_numeric': 0.0, 'dev_macro_f1': 0.7871}

LLM self-check seconds per claim: {'1.5B': 0.225, '0.5B': 0.141}

## Setting: quote

Split `dev`: 61 claims {'supported': 20, 'unsupported': 22, 'contradicted': 19}.

| system | macro-F1 | accuracy | supported P / R / F1 | unsupported F1 | contradicted F1 | supported-vs-not P / R / F1 |
|---|---|---|---|---|---|---|
| nli_raw_argmax | 0.68 | 0.69 | 0.85 / 0.55 / 0.67 | 0.73 | 0.65 | 0.85 / 0.55 / 0.67 |
| nli_norm_argmax | 0.69 | 0.70 | 0.76 / 0.65 / 0.70 | 0.75 | 0.62 | 0.76 / 0.65 / 0.70 |
| nli_norm_tuned | 0.77 | 0.77 | 0.93 / 0.70 / 0.80 | 0.79 | 0.72 | 0.93 / 0.70 / 0.80 |
| full | 0.77 | 0.77 | 0.93 / 0.70 / 0.80 | 0.75 | 0.76 | 0.93 / 0.70 / 0.80 |
| full_minus_numeric | 0.75 | 0.75 | 0.93 / 0.65 / 0.76 | 0.78 | 0.72 | 0.93 / 0.65 / 0.76 |
| full_minus_grounding | 0.79 | 0.79 | 0.94 / 0.75 / 0.83 | 0.77 | 0.76 | 0.94 / 0.75 / 0.83 |
| llm_selfcheck_1.5B | 0.51 | 0.54 | 0.48 / 1.00 / 0.65 | 0.40 | 0.48 | 0.48 / 1.00 / 0.65 |
| llm_selfcheck_0.5B | 0.29 | 0.39 | 0.36 / 1.00 / 0.53 | 0.00 | 0.33 | 0.36 / 1.00 / 0.53 |

Thresholds tuned on this split (grid in config verification.tuning):

- nli_norm_tuned: {'support': 0.5, 'contradict': 0.05, 'contradict_numeric': 1.01, 'dev_macro_f1': 0.7699}
- full: {'support': 0.1, 'contradict': 0.6, 'contradict_numeric': 0.1, 'dev_macro_f1': 0.7731}
- full_minus_numeric: {'support': 0.5, 'contradict': 0.05, 'contradict_numeric': 1.01, 'dev_macro_f1': 0.7527}
- full_minus_grounding: {'support': 0.1, 'contradict': 0.6, 'contradict_numeric': 0.1, 'dev_macro_f1': 0.7891}

LLM self-check seconds per claim: {'1.5B': 0.217, '0.5B': 0.14}
