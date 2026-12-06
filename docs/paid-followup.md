# Paid-model follow-up: rare-class triage

On 2026-12-05, we tested GPT-4.1 Mini through OpenRouter on Reuters grain and Emotions surprise. Before every paid request the application checked that the OpenRouter key had a non-resetting limit of at most $5; the user's overall authorized ceiling was $10. At the final check, OpenRouter reported $0.3480724 of lifetime usage on that key. This includes completed audits, pilot calls, cached-study calls and interrupted requests charged to that key, but not any separate credit-purchase fees or charges to other keys.

## What changed

* Increased the available pool rather than subsampling only 1,000 records.
* Compared random, cluster, LTS-inspired, LTS-inspired uncertainty and task-description TF-IDF search at equal requested-label budgets of 25, 50 and 100. Search ranks text using the task description, without using reference labels. Each downstream classifier trains on model-generated labels.
* Selected decision thresholds by maximizing F1 on a separate validation set. A new random split allocated 1,000 records to validation. This was an exploratory follow-up chosen after inspecting earlier test results, not a pre-registered confirmation.
* For emotion, revised the prompt after examining an audit of reference-labeled examples: the wider definition includes curiosity and related reactions. Excluded all 200 prompt/audit examples before the new split. This changes the evaluated population, and the definition may not match every human interpretation of surprise.

## Results at 100 requested labels

On the calibrated grain split, task-description search achieved precision 0.70, recall 0.70 and F1 0.70. In concrete terms, it found 7 of the 10 reference-positive test articles and flagged 3 non-grain articles. The search method selected the same records and produced the same result across the three seeds; the displayed zero standard deviation is **not** evidence of stability across independent samples. The same run found only 7 grain examples in validation and 10 in test, making the scores sensitive to individual articles. See [the calibrated grain results](../results/paid_study/r8_grain_calibrated/report.md) and [fixed-threshold comparison](../results/paid_study/r8_grain_fixed/report.md).

On the audit-excluded emotion split, the LTS-inspired method had average F1 0.115, random sampling 0.110, LTS-inspired uncertainty 0.109, search 0.102 and cluster sampling 0.058 at 100 labels. These are averages across three seeds on the **same** split, not independent confirmation. The emotion test set contained 135 reference positives. See [the emotion comparison](../results/paid_study/emotions_100/report.md).

The emotion comparison used equal requested budgets. One LTS-uncertainty trajectory had an unusable response, leaving it with 99 usable labels at the 100-request budget; the other paid-study trajectories in these completed comparisons had all requested labels available.

An exploratory follow-up combined search and random selection. At 100 labels it averaged precision 0.083, recall 0.202, and F1 0.117. At 400 labels it averaged precision 0.156, recall 0.291 and F1 0.200. This 400-label run did not compare the other methods at 400 labels and reused an examined test split, so it is not evidence that mixed search is best. See [the mixed-budget results](../results/paid_study/emotions_mixed_400/report.md).

## Label audits

The grain audit deliberately sampled 20 reference-positive and 80 reference-negative records. The model matched 99 of 100 reference labels: precision 1.00, recall 0.95, F1 0.974. The original emotion wording matched 4 of 20 reference-positive examples; after revising the wording, a **different**, non-overlapping 100-record audit returned precision 0.929, recall 0.650 and F1 0.765. These are enriched samples and do not estimate population precision. Different audit samples mean the two emotion results are not a controlled paired comparison. Dataset labels are not independent human review.

## Remaining limitations

The original LTS implementation has not been reproduced: the `lts` method here is an approximation with a different classifier, clustering and acceptance loop. Threshold calibration, prompt development and follow-up experiments occurred after earlier results were inspected, so the numbers are exploratory. Human review is pending. A defensible final assessment needs an untouched independent test set or external dataset, additional independent splits, a matched original-LTS baseline, and independent review of label disagreements.
