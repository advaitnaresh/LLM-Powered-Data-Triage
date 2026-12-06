# Paid-model rare-class experiment

Exploratory study using GPT-4.1 Mini and three sampling seeds, with one fixed split. Only one method was run here, so this is not an equal-budget comparison with other methods. The query method ranks the pool by TF-IDF similarity to the task description; query_mixed combines high-scoring records with random samples. Neither uses reference labels to rank records.

Records in `data/splits/emotions_prompt_audit_ids.csv` were excluded before splitting because they appeared in prompt-development or audit samples. This changes the dataset prevalence; prior studies still used the same underlying dataset.
Decision-threshold mode: validation_f1. Validation-F1 mode chooses thresholds using validation labels only. This follow-up was designed after observing earlier held-out results, so it remains exploratory, not a pristine confirmation.

Pool: 14798 records, 504 reference positives. Validation: 1000 records, 34 positives. Test: 3950 records, 135 positives.

## Results

Mean ± sample standard deviation across seeds; not confidence intervals.

| Budget | Method | Precision | Recall | F1 | Reference positives selected |
| --- | --- | --- | --- | --- | --- |
| 25 | query_mixed | 0.054 ± 0.002 | 0.301 ± 0.090 | 0.091 ± 0.005 | 8.000 ± 0.000 |
| 50 | query_mixed | 0.057 ± 0.004 | 0.262 ± 0.064 | 0.093 ± 0.008 | 16.000 ± 0.000 |
| 100 | query_mixed | 0.083 ± 0.007 | 0.202 ± 0.035 | 0.117 ± 0.008 | 27.333 ± 1.528 |
| 200 | query_mixed | 0.103 ± 0.020 | 0.230 ± 0.061 | 0.139 ± 0.016 | 45.667 ± 1.528 |
| 400 | query_mixed | 0.156 ± 0.029 | 0.291 ± 0.042 | 0.200 ± 0.015 | 77.000 ± 0.000 |

## Labeling effort

This invocation requested 1200 labels, made 489 paid model calls, reused 711 cached responses, and recorded $0.0369 in model charges. Across 0 result rows, usable labels were fewer than requested; the invocation recorded 0 parsing failures and 0 refusals. Previous runs, probes and the audit are separate; the provider key's usage is authoritative for total spending.

## Label audit

The model labeled 100 records in an enriched reference sample containing 20 positives. Against those dataset labels, precision was 0.929, recall 0.650, and F1 0.765; audit model charges were $0.0075. This intentionally enriched sample is not representative of prevalence, and dataset labels do not replace independent human review.

## Limitations

The LTS method is an approximation and is not a reproduction of the original end-to-end implementation. The validation and test sets contain very few positive cases; small differences are unstable. A single split and three seeds cannot establish generalization. Query selection can be identical across seeds, so seeds do not necessarily provide independent repetitions. Pool reference labels are used only for evaluation and the audit, not for model training or query ranking. Independent human review remains pending.
