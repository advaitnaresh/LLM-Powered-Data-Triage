# Locked 20 Newsgroups follow-up

The plan and code were committed before the held-out evaluation. The previously unused sci.space task comes from the benchmark training portion; the benchmark's original test portion was not used. Reference labels support validation, held-out evaluation and post-hoc sample-label agreement; they are not used for selecting examples or training. The downstream classifiers are trained on labels from GPT-4.1 Mini.

Pool: 3500 records (179 reference positives); validation: 1000 (53 positives); held-out: 2195 (115 positives).

## Final-budget results

Each method requested 200 labels. Values are mean ± sample standard deviation across three sampling seeds on the same test split, not confidence intervals.

| Method | Precision | Recall | F1 | Reference positives selected | Usable labels |
| --- | --- | --- | --- | --- | --- |
| cluster | 0.410 ± 0.115 | 0.252 ± 0.100 | 0.308 ± 0.099 | 8.000 ± 2.646 | 200.000 ± 0.000 |
| lts | 0.298 ± 0.080 | 0.241 ± 0.063 | 0.259 ± 0.041 | 5.333 ± 2.517 | 200.000 ± 0.000 |
| lts_uncertainty | 0.667 ± 0.172 | 0.345 ± 0.078 | 0.438 ± 0.032 | 48.000 ± 3.606 | 200.000 ± 0.000 |
| query_mixed | 0.524 ± 0.196 | 0.380 ± 0.049 | 0.425 ± 0.041 | 69.333 ± 1.155 | 200.000 ± 0.000 |
| random | 0.554 ± 0.257 | 0.301 ± 0.074 | 0.359 ± 0.074 | 10.000 ± 3.606 | 200.000 ± 0.000 |
| upstream_thompson | 0.312 ± 0.140 | 0.180 ± 0.028 | 0.216 ± 0.013 | 7.333 ± 3.786 | 200.000 ± 0.000 |

## Model-label agreement

Agreement is measured against the benchmark's reference labels on the selected records. The samples differ by method and are not representative estimates of full-pool label quality; they are not human review.

| Method | Label precision | Label recall | Label F1 |
| --- | --- | --- | --- |
| cluster | 1.000 | 0.530 | 0.674 |
| lts | 0.917 | 0.658 | 0.718 |
| lts_uncertainty | 0.949 | 0.791 | 0.862 |
| query_mixed | 0.948 | 0.789 | 0.861 |
| random | 0.967 | 0.685 | 0.796 |
| upstream_thompson | 0.944 | 0.541 | 0.679 |

## Labeling effort and deployment

The comparison requested 3600 labels, made 1996 paid model calls, reused 1604 cached responses, and recorded $0.2873 in model charges in this invocation. Provider key usage includes other experiments and is the authoritative total. Some selections are shared between methods, making incremental costs order-dependent.

| Method | Mean cost for 200 labels if paid separately | Illustrative cost to label all eligible non-evaluation records |
| --- | --- | --- |
| cluster | $0.0310 | $1.2072 |
| lts | $0.0274 | $1.0672 |
| lts_uncertainty | $0.0343 | $1.3336 |
| query_mixed | $0.0299 | $1.1639 |
| random | $0.0278 | $1.0800 |
| upstream_thompson | $0.0299 | $1.1625 |

The whole-pool figures extrapolate from selected samples and can be biased by selection and text length. They are not a measured full-dataset labeling bill, and exclude LLM retries, validation-label cost, and local compute. Costs and provider prices can change.

A query-mixed seed-0 classifier was rebuilt from 200 LLM labels and used to predict the 7578 remaining non-evaluation records, including those outside the capped sampling pool. It took 0.116 seconds to train and 0.857 seconds for those predictions on this machine. The model and predictions remain local under the ignored output directory; using seed 0 is an example, not a selection of the best test run.

## Interpretation and limitations

The uncertainty and mixed-query extensions had higher average F1 than the upstream sampler and random sampling in this single split. The upstream sampler itself was run from the pinned original source with prediction filtering off, but the classifier and reward loop were shared across methods. It is not a reproduction of original end-to-end BERT/LDA LTS. One split and three seeds do not prove generalization, and method selection on these results is post hoc. Newsgroup membership is an imperfect proxy for the semantic task prompt. Human review of model labels is still pending. An adapted original-BERT reference is tracked separately; see experiment status.

## Adapted original-code reference

The upstream LDA, Thompson sampling, BERT training and accept/reject loop completed 10 rounds and selected 193 records. On the same held-out set, positive-class precision was 0.000, recall 0.000, and F1 0.000. This is one run; it made 173 model calls with 20 cache hits and incurred $0.0263 in model charges.

The nominal budget was 200, but the source returned 193 records because it does not fill short cluster batches; the shared-pipeline methods used 200. Consequently this is not an exact equal-label comparison.

Changes made for task compatibility and available hardware: task-specific OpenRouter labeler, MPS device when available, weight_decay=0.0, local tokenizer and BERT weights, 128-token input, 2 epochs, train batch 4, evaluation batch 16, gradient clipping disabled. Input preprocessing also differs from the wildlife example. The original accept/reject decision uses weighted validation F1, not the positive-class F1 reported above. These changes, one seed, and post-hoc design mean this is not a faithful replication or a controlled sampling-only comparison.

## Post-hoc paired bootstrap

The following 95% percentile intervals resample held-out records together across methods, then average the three seed-level F1 scores. They are conditional on the fitted models and this single split, do not account for prompt or method selection, and assume records are independent despite possible related posts. This analysis was added after seeing results and is exploratory.

| Method | Mean F1 difference versus random | 95% percentile interval |
| --- | --- | --- |
| cluster | -0.050 | [-0.109, 0.015] |
| upstream_thompson | -0.142 | [-0.201, -0.087] |
| lts | -0.100 | [-0.155, -0.045] |
| lts_uncertainty | 0.078 | [0.020, 0.133] |
| query_mixed | 0.066 | [0.010, 0.122] |

## Qualitative label check

An assistant, not a human, reviewed ten blinded training-pool records from a disagreement-enriched sample. Nine had a clear judgment; the LLM agreed with those nine, while three differed from their newsgroup reference labels. One record was unclear. The small, nonrepresentative review illustrates that group membership and semantic relevance can disagree; it is not an accuracy estimate or independent human validation. See [qualitative review](../../docs/qualitative-review.md).

## References

- [Original LTS paper](https://dl.acm.org/doi/10.1145/3725256)
- [VIDA-NYU/LTS source](https://github.com/VIDA-NYU/LTS)
- [scikit-learn 20 Newsgroups documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html)
- [GPT-4.1 Mini on OpenRouter](https://openrouter.ai/openai/gpt-4.1-mini)
