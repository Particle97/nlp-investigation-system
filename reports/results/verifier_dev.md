# Verifier on the DEV split of eval/verifier_claims.jsonl (tuning data: a fit, not a held-out result)

Split `dev`: 61 claims {'supported': 20, 'unsupported': 22, 'contradicted': 19}.

| system | macro-F1 | accuracy | supported P / R / F1 | unsupported F1 | contradicted F1 | supported-vs-not P / R / F1 |
|---|---|---|---|---|---|---|
| nli_raw_argmax | 0.66 | 0.67 | 0.80 / 0.40 / 0.53 | 0.72 | 0.72 | 0.80 / 0.40 / 0.53 |
| nli_norm_argmax | 0.68 | 0.69 | 0.79 / 0.55 / 0.65 | 0.71 | 0.69 | 0.79 / 0.55 / 0.65 |
| nli_norm_tuned | 0.74 | 0.74 | 0.86 / 0.60 / 0.71 | 0.74 | 0.76 | 0.86 / 0.60 / 0.71 |
| full | 0.76 | 0.75 | 0.92 / 0.60 / 0.73 | 0.71 | 0.84 | 0.92 / 0.60 / 0.73 |
| full_minus_numeric | 0.72 | 0.72 | 0.92 / 0.55 / 0.69 | 0.71 | 0.76 | 0.92 / 0.55 / 0.69 |
| full_minus_grounding | 0.78 | 0.77 | 0.93 / 0.65 / 0.76 | 0.72 | 0.84 | 0.93 / 0.65 / 0.76 |
| llm_selfcheck_1.5B | 0.51 | 0.54 | 0.48 / 1.00 / 0.65 | 0.40 | 0.48 | 0.48 / 1.00 / 0.65 |
| llm_selfcheck_0.5B | 0.29 | 0.39 | 0.36 / 1.00 / 0.53 | 0.00 | 0.33 | 0.36 / 1.00 / 0.53 |

Thresholds tuned on this split (grid in config verification.tuning):

- nli_norm_tuned: {'support': 0.3, 'contradict': 0.25, 'contradict_numeric': 1.01, 'dev_macro_f1': 0.7371}
- full: {'support': 0.1, 'contradict': 0.6, 'contradict_numeric': 0.0, 'dev_macro_f1': 0.7584}
- full_minus_numeric: {'support': 0.95, 'contradict': 0.25, 'contradict_numeric': 1.01, 'dev_macro_f1': 0.7222}
- full_minus_grounding: {'support': 0.1, 'contradict': 0.6, 'contradict_numeric': 0.0, 'dev_macro_f1': 0.7756}

LLM self-check seconds per claim: {'1.5B': 0.266, '0.5B': 0.136}
