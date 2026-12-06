# Paid-model rare-class experiment

Exploratory study using GPT-4.1 Mini and three sampling seeds, with one fixed split. All methods have equal requested-label budgets. The query method ranks the pool by TF-IDF similarity to the task description; query_mixed combines high-scoring records with random samples. Neither uses reference labels to rank records.

Records in `data/splits/emotions_prompt_audit_ids.csv` were excluded before splitting because they appeared in prompt-development or audit samples. This changes the dataset prevalence; prior studies still used the same underlying dataset.
Decision-threshold mode: validation_f1. Validation-F1 mode chooses thresholds using validation labels only. This follow-up was designed after observing earlier held-out results, so it remains exploratory, not a pristine confirmation.

Pool: 14798 records, 504 reference positives. Validation: 1000 records, 34 positives. Test: 3950 records, 135 positives.

## Results

Mean ± sample standard deviation across seeds; not confidence intervals.

| Budget | Method | Precision | Recall | F1 | Reference positives selected |
| --- | --- | --- | --- | --- | --- |
| 25 | cluster | 0.042 ± 0.072 | 0.035 ± 0.060 | 0.038 ± 0.065 | 1.000 ± 1.732 |
| 25 | lts | 0.063 ± 0.023 | 0.225 ± 0.081 | 0.094 ± 0.029 | 1.000 ± 1.000 |
| 25 | lts_uncertainty | 0.068 ± 0.045 | 0.121 ± 0.098 | 0.078 ± 0.055 | 2.667 ± 3.786 |
| 25 | query | 0.048 ± 0.000 | 0.348 ± 0.000 | 0.084 ± 0.000 | 15.000 ± 0.000 |
| 25 | random | 0.036 ± 0.011 | 0.412 ± 0.512 | 0.056 ± 0.010 | 0.000 ± 0.000 |
| 50 | cluster | 0.048 ± 0.044 | 0.336 ± 0.441 | 0.066 ± 0.056 | 1.667 ± 2.082 |
| 50 | lts | 0.149 ± 0.155 | 0.146 ± 0.112 | 0.110 ± 0.059 | 2.667 ± 2.517 |
| 50 | lts_uncertainty | 0.295 ± 0.312 | 0.086 ± 0.034 | 0.108 ± 0.054 | 8.333 ± 3.786 |
| 50 | query | 0.046 ± 0.000 | 0.296 ± 0.000 | 0.080 ± 0.000 | 26.000 ± 0.000 |
| 50 | random | 0.040 ± 0.002 | 0.210 ± 0.082 | 0.066 ± 0.005 | 1.333 ± 0.577 |
| 100 | cluster | 0.057 ± 0.025 | 0.074 ± 0.052 | 0.058 ± 0.027 | 4.000 ± 2.646 |
| 100 | lts | 0.152 ± 0.125 | 0.106 ± 0.045 | 0.115 ± 0.068 | 7.000 ± 7.211 |
| 100 | lts_uncertainty | 0.402 ± 0.437 | 0.190 ± 0.202 | 0.109 ± 0.026 | 22.667 ± 7.234 |
| 100 | query | 0.064 ± 0.000 | 0.252 ± 0.000 | 0.102 ± 0.000 | 44.000 ± 0.000 |
| 100 | random | 0.070 ± 0.028 | 0.368 ± 0.207 | 0.110 ± 0.030 | 4.000 ± 1.732 |

## Labeling effort

This invocation requested 1500 labels, made 1098 paid model calls, reused 402 cached responses, and recorded $0.0821 in model charges. Across 3 result rows, usable labels were fewer than requested; the invocation recorded 1 parsing failures and 0 refusals. Previous runs, probes and the audit are separate; the provider key's usage is authoritative for total spending.

## Label audit

The model labeled 100 records in an enriched reference sample containing 20 positives. Against those dataset labels, precision was 0.929, recall 0.650, and F1 0.765; audit model charges were $0.0075. This intentionally enriched sample is not representative of prevalence, and dataset labels do not replace independent human review.

## Limitations

The LTS method is an approximation and is not a reproduction of the original end-to-end implementation. The validation and test sets contain very few positive cases; small differences are unstable. A single split and three seeds cannot establish generalization. Query selection can be identical across seeds, so seeds do not necessarily provide independent repetitions. Pool reference labels are used only for evaluation and the audit, not for model training or query ranking. Independent human review remains pending.
