# Paid-model rare-class experiment

Exploratory study using GPT-4.1 Mini and three sampling seeds, with one fixed split. All methods have equal requested-label budgets. The query method ranks the pool by TF-IDF similarity to the task description; query_mixed combines high-scoring records with random samples. Neither uses reference labels to rank records.

Decision-threshold mode: validation_f1. Validation-F1 mode chooses thresholds using validation labels only. This follow-up was designed after observing earlier held-out results, so it remains exploratory, not a pristine confirmation.

Pool: 5076 records, 34 reference positives. Validation: 1000 records, 7 positives. Test: 1519 records, 10 positives.

## Results

Mean ± sample standard deviation across seeds; not confidence intervals.

| Budget | Method | Precision | Recall | F1 | Reference positives selected |
| --- | --- | --- | --- | --- | --- |
| 25 | cluster | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 25 | lts | 0.067 ± 0.115 | 0.200 ± 0.346 | 0.100 ± 0.173 | 0.667 ± 1.155 |
| 25 | lts_uncertainty | 0.250 ± 0.433 | 0.100 ± 0.173 | 0.143 ± 0.247 | 0.333 ± 0.577 |
| 25 | query | 1.000 ± 0.000 | 0.100 ± 0.000 | 0.182 ± 0.000 | 23.000 ± 0.000 |
| 25 | random | 0.044 ± 0.077 | 0.067 ± 0.115 | 0.053 ± 0.092 | 0.000 ± 0.000 |
| 50 | cluster | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 50 | lts | 0.062 ± 0.108 | 0.200 ± 0.346 | 0.095 ± 0.165 | 0.667 ± 1.155 |
| 50 | lts_uncertainty | 0.167 ± 0.289 | 0.167 ± 0.289 | 0.167 ± 0.289 | 1.000 ± 1.732 |
| 50 | query | 1.000 ± 0.000 | 0.100 ± 0.000 | 0.182 ± 0.000 | 32.000 ± 0.000 |
| 50 | random | 0.042 ± 0.072 | 0.067 ± 0.115 | 0.051 ± 0.089 | 0.000 ± 0.000 |
| 100 | cluster | 0.020 ± 0.035 | 0.067 ± 0.115 | 0.031 ± 0.054 | 0.333 ± 0.577 |
| 100 | lts | 0.117 ± 0.202 | 0.233 ± 0.404 | 0.156 ± 0.269 | 0.667 ± 1.155 |
| 100 | lts_uncertainty | 0.292 ± 0.505 | 0.233 ± 0.404 | 0.259 ± 0.449 | 5.667 ± 9.815 |
| 100 | query | 0.700 ± 0.000 | 0.700 ± 0.000 | 0.700 ± 0.000 | 32.000 ± 0.000 |
| 100 | random | 0.056 ± 0.096 | 0.067 ± 0.115 | 0.061 ± 0.105 | 0.000 ± 0.000 |

## Labeling effort

This invocation requested 1500 labels, made 781 paid model calls, reused 719 cached responses, and recorded $0.0792 in model charges. Across 0 result rows, usable labels were fewer than requested; the invocation recorded 0 parsing failures and 0 refusals. Previous runs, probes and the audit are separate; the provider key's usage is authoritative for total spending.

## Label audit

The model labeled 100 records in an enriched reference sample containing 20 positives. Against those dataset labels, precision was 1.000, recall 0.950, and F1 0.974; audit model charges were $0.0118. This intentionally enriched sample is not representative of prevalence, and dataset labels do not replace independent human review.

## Limitations

The LTS method is an approximation and is not a reproduction of the original end-to-end implementation. The validation and test sets contain very few positive cases; small differences are unstable. A single split and three seeds cannot establish generalization. Query selection can be identical across seeds, so seeds do not necessarily provide independent repetitions. Pool reference labels are used only for evaluation and the audit, not for model training or query ranking. Independent human review remains pending.
