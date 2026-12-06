# Paid-model rare-class experiment

Exploratory study using GPT-4.1 Mini and three sampling seeds, with one fixed split. All methods have equal requested-label budgets. The query method ranks the pool by TF-IDF similarity to the task description; query_mixed combines high-scoring records with random samples. Neither uses reference labels to rank records.

Decision-threshold mode: fixed. Validation-F1 mode chooses thresholds using validation labels only. This follow-up was designed after observing earlier held-out results, so it remains exploratory, not a pristine confirmation.

Pool: 5776 records, 39 reference positives. Validation: 300 records, 2 positives. Test: 1519 records, 10 positives.

## Results

Mean ± sample standard deviation across seeds; not confidence intervals.

| Budget | Method | Precision | Recall | F1 | Reference positives selected |
| --- | --- | --- | --- | --- | --- |
| 25 | cluster | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 25 | lts | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 25 | lts_uncertainty | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 25 | query | 0.007 ± 0.000 | 1.000 ± 0.000 | 0.013 ± 0.000 | 24.000 ± 0.000 |
| 25 | random | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 50 | cluster | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 50 | lts | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 1.732 |
| 50 | lts_uncertainty | 0.233 ± 0.404 | 0.233 ± 0.404 | 0.233 ± 0.404 | 3.333 ± 5.774 |
| 50 | query | 0.007 ± 0.000 | 1.000 ± 0.000 | 0.014 ± 0.000 | 35.000 ± 0.000 |
| 50 | random | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 |
| 100 | cluster | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 100 | lts | 0.333 ± 0.577 | 0.033 ± 0.058 | 0.061 ± 0.105 | 2.333 ± 2.309 |
| 100 | lts_uncertainty | 0.208 ± 0.361 | 0.167 ± 0.289 | 0.185 ± 0.321 | 4.667 ± 5.508 |
| 100 | query | 0.040 ± 0.000 | 1.000 ± 0.000 | 0.077 ± 0.000 | 36.000 ± 0.000 |
| 100 | random | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 |

## Labeling effort

This invocation requested 1500 labels, made 759 paid model calls, reused 741 cached responses, and recorded $0.0792 in model charges. Across 0 result rows, usable labels were fewer than requested; the invocation recorded 0 parsing failures and 0 refusals. Previous runs, probes and the audit are separate; the provider key's usage is authoritative for total spending.

## Label audit

The model labeled 100 records in an enriched reference sample containing 20 positives. Against those dataset labels, precision was 1.000, recall 0.950, and F1 0.974; audit model charges were $0.0118. This intentionally enriched sample is not representative of prevalence, and dataset labels do not replace independent human review.

## Limitations

The LTS method is an approximation and is not a reproduction of the original end-to-end implementation. The validation and test sets contain very few positive cases; small differences are unstable. A single split and three seeds cannot establish generalization. Query selection can be identical across seeds, so seeds do not necessarily provide independent repetitions. Pool reference labels are used only for evaluation and the audit, not for model training or query ranking. Independent human review remains pending.
