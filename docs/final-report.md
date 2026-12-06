# LLM-Powered Data Triage: Final Project Report

## Abstract

This project investigates whether strategically selected, LLM-labeled examples can train a smaller classifier for text triage outside the wildlife-advertisement setting of [LTS](https://dl.acm.org/doi/10.1145/3725256). We built a reusable pipeline and evaluated Reuters R8, Emotions, and a separately planned 20 Newsgroups task. In the locked Newsgroups comparison, the uncertainty and mixed-search extensions exceeded the directly executed upstream sampler's average positive-class F1 in the shared lightweight pipeline. This is evidence for that task and split, not proof of generalization or a faithful reproduction of the original end-to-end system.

## Research questions

1. How do sampling methods compare at the same LLM-label budget?
2. What happens when the target class is rare?
3. Can a reusable extension improve selection without labeling the whole dataset?

## Data and protocol

Earlier exploratory work used R8 earnings and grain and Emotions surprise. For a new task, we fixed a plan before running the final Newsgroups evaluation: sci.space versus the other categories, using only the benchmark training portion. Headers, footers and quotations were removed and records truncated to 4,000 characters. We cleaned, deduplicated and split the data before sampling. The benchmark's original test portion was not used.

The locked task used a 3500-record pool (179 positive references), 1000 validation records (53 positives), and a 2195-record held-out set (115 positives). Three sampling seeds share this single held-out split. Benchmark labels are used for validation, post-hoc agreement and final evaluation; selected training records receive labels from GPT-4.1 Mini, not benchmark labels.

## Method

All methods use the same TF-IDF/logistic classifier and a threshold selected on validation F1. We compare random sampling, equal-share cluster sampling, the pinned upstream Thompson sampler with prediction filtering disabled, our LTS-inspired bandit, its uncertainty extension, and a mixed task-description-search/random strategy. At 100 requests, test metrics were withheld; held-out evaluation occurred at 200 requests. Clustering uses K-means in the shared framework. The direct upstream sampler is not the complete original BERT/LDA LTS pipeline.

## Locked Newsgroups results

Mean ± sample standard deviation across three seeds, all evaluated on the same held-out set:

| Method | Precision | Recall | F1 | Reference positives sampled |
| --- | --- | --- | --- | --- |
| cluster | 0.410 ± 0.115 | 0.252 ± 0.100 | 0.308 ± 0.099 | 8.000 ± 2.646 |
| lts | 0.298 ± 0.080 | 0.241 ± 0.063 | 0.259 ± 0.041 | 5.333 ± 2.517 |
| lts_uncertainty | 0.667 ± 0.172 | 0.345 ± 0.078 | 0.438 ± 0.032 | 48.000 ± 3.606 |
| query_mixed | 0.524 ± 0.196 | 0.380 ± 0.049 | 0.425 ± 0.041 | 69.333 ± 1.155 |
| random | 0.554 ± 0.257 | 0.301 ± 0.074 | 0.359 ± 0.074 | 10.000 ± 3.606 |
| upstream_thompson | 0.312 ± 0.140 | 0.180 ± 0.028 | 0.216 ± 0.013 | 7.333 ± 3.786 |

A post-hoc paired bootstrap over test records estimated the 95% percentile interval for the mean F1 difference versus random as [0.020, 0.133] for uncertainty and [0.010, 0.122] for mixed search. This analysis conditions on these trained models and one split, was not pre-registered, does not adjust for multiple comparisons, and treats potentially related posts as independent. It does not establish generalization to other datasets.

The uncertainty and mixed-search variants performed better on average than the upstream sampler in this shared pipeline, while retrieving more reference positives in the sample. The result does not isolate every cause: class discovery, label quality and validation thresholding all matter. The standard deviations reflect sampling on one split and should not be read as confidence intervals.

## Earlier rare-class experiments

In an exploratory Reuters grain follow-up, targeted search with a validation-selected threshold reached precision, recall and F1 of 0.70 on a test set containing ten positive articles. The search runs selected the same records; the zero across-seed deviation is not evidence of reproducibility. In Emotions, mixed search with 400 labels reached mean precision 0.156, recall 0.291 and F1 0.200. Only the mixed method was evaluated at that budget. These follow-ups reused datasets and were refined after earlier results, so they are exploratory. See [paid follow-up](paid-followup.md) for audits, budgets and prompt changes.

## Labeling effort and operational output

The locked comparison requested 3600 labels, made 1996 paid model calls, reused 1604 cached responses and incurred $0.2873 in model charges during that invocation. Cross-method cache reuse makes per-method incremental charges order-dependent. For a stand-alone query-mixed run, recorded responses averaged $0.0299 for 200 labels. Extrapolating selected-example costs to all eligible records is only illustrative because selected texts may differ in length and content; it excludes reference-label acquisition, retries, and local compute.

The seed-0 query-mixed classifier was retrained using 200 LLM labels and produced predictions for 7578 remaining eligible records. The model, text and predictions are local in the ignored outputs directory, so source records are not redistributed in the repository.

## Adapted original-code reference

A separate single run of the upstream LDA, Thompson sampler, BERT training and accept/reject loop selected 193 records in 10 rounds. Positive-class held-out precision was 0.000, recall 0.000 and F1 0.000. Resource constraints required 128-token inputs, two epochs, smaller batches and disabled gradient clipping. We adapted the wildlife labeler to this task, used MPS and shared cleaned input. The upstream accept/reject metric is weighted validation F1. These changes and the single seed and the shortfall against the shared pipeline's 200 labels make this an adapted reference, not a faithful full-compute replication or a controlled sampling-only comparison. See [reference setup](upstream-reference.md).

## Qualitative label check

An assistant reviewed ten blinded training-pool examples drawn from a disagreement-enriched sample. Nine had a clear judgment and one was unclear; three of the nine differed from their newsgroup reference labels. The study's LLM labeler agreed with the assistant on the nine decisive cases. This small, nonrepresentative, AI-led check illustrates the gap between newsgroup membership and the semantic prompt. It is not independent human review or a population-accuracy estimate. See [qualitative review](qualitative-review.md).

## Limitations and next steps

The locked study uses one task and one shared held-out split, so it is not a universal proof. Newsgroup category labels do not always correspond exactly to the semantic prompt. The previous emotion prompt was changed after label-audit inspection. The paid follow-up and original-code adaptation were not pre-registered as independent confirmation. Human review is pending; model/reference agreement is not a substitute. Additional external datasets, independent splits, verified labels, and a full-compute original LTS reproduction are needed before a broad scientific claim.

## Reproducibility and references

The [locked plan](confirmation-plan.md), dataset preparation, configurations, source checksums, result tables, audit metadata and costs are in this repository. Raw datasets, API responses, model weights and predictions remain local and are ignored by Git.

- [Original LTS paper](https://dl.acm.org/doi/10.1145/3725256)
- [VIDA-NYU/LTS source](https://github.com/VIDA-NYU/LTS)
- [scikit-learn 20 Newsgroups dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html)
- [Reuters R8 dataset source](https://www.kaggle.com/datasets/thedevastator/uncovering-financial-insights-with-the-reuters-2)
- [Emotions dataset source](https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp)
