"""Assemble the final research report from saved, measured results."""
import json
from pathlib import Path

import pandas as pd


def main():
    root = Path("outputs/newsgroups_space_confirmation")
    results = pd.read_csv(root / "results.csv")
    final = results[results.budget == 200]
    if len(final) != 18 or final.test_f1.isna().any():
        raise ValueError("The locked study must finish before generating the final report")
    test = pd.read_csv(root / "split_test.csv")
    val = pd.read_csv(root / "split_val.csv")
    pool = pd.read_csv(root / "split_pool.csv")
    cost = pd.read_csv(root / "cost_analysis.csv")
    usage = json.loads((root / "label_stats.json").read_text())
    deployment = json.loads((root / "triage_query_mixed_seed0/metadata.json").read_text())
    reference = Path("outputs/upstream_reference_reduced")
    ref_metrics = reference / "holdout_metrics.json"
    metrics = ["test_precision", "test_recall", "test_f1", "n_gold_pos_in_sample"]
    grouped = final.groupby("method")[metrics].agg(["mean", "std"])
    lines = ["# LLM-Powered Data Triage: Final Project Report", "",
             "## Abstract", "",
             "This project investigates whether strategically selected, LLM-labeled examples can train a "
             "smaller classifier for text triage outside the wildlife-advertisement setting of "
             "[LTS](https://dl.acm.org/doi/10.1145/3725256). We built a reusable pipeline and evaluated "
             "Reuters R8, Emotions, and a separately planned 20 Newsgroups task. In the locked Newsgroups "
             "comparison, the uncertainty and mixed-search extensions exceeded the directly executed "
             "upstream sampler's average positive-class F1 in the shared lightweight pipeline. This "
             "is evidence for that task and split, not proof of generalization or a faithful reproduction "
             "of the original end-to-end system.", "",
             "## Research questions", "",
             "1. How do sampling methods compare at the same LLM-label budget?",
             "2. What happens when the target class is rare?",
             "3. Can a reusable extension improve selection without labeling the whole dataset?", "",
             "## Data and protocol", "",
             "Earlier exploratory work used R8 earnings and grain and Emotions surprise. For a new task, "
             "we fixed a plan before running the final Newsgroups evaluation: sci.space versus the other "
             "categories, using only the benchmark training portion. Headers, footers and quotations "
             "were removed and records truncated to 4,000 characters. We cleaned, deduplicated and "
             "split the data before sampling. The benchmark's original test portion was not used.", "",
             f"The locked task used a {len(pool)}-record pool ({int(pool.gold.sum())} positive references), "
             f"{len(val)} validation records ({int(val.gold.sum())} positives), and a {len(test)}-record "
             f"held-out set ({int(test.gold.sum())} positives). Three sampling seeds share this single "
             "held-out split. Benchmark labels are used for validation, post-hoc agreement and final "
             "evaluation; selected training records receive labels from GPT-4.1 Mini, not benchmark labels.", "",
             "## Method", "",
             "All methods use the same TF-IDF/logistic classifier and a threshold selected on validation "
             "F1. We compare random sampling, equal-share cluster sampling, the pinned upstream Thompson "
             "sampler with prediction filtering disabled, our LTS-inspired bandit, its uncertainty "
             "extension, and a mixed task-description-search/random strategy. At 100 requests, test "
             "metrics were withheld; held-out evaluation occurred at 200 requests. Clustering uses "
             "K-means in the shared framework. The direct upstream sampler is not the complete original "
             "BERT/LDA LTS pipeline.", "",
             "## Locked Newsgroups results", "",
             "Mean ± sample standard deviation across three seeds, all evaluated on the same held-out set:", "",
             "| Method | Precision | Recall | F1 | Reference positives sampled |",
             "| --- | --- | --- | --- | --- |"]
    for name, row in grouped.iterrows():
        values = [f"{row[(m, 'mean')]:.3f} ± {row[(m, 'std')]:.3f}" for m in metrics]
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    boot_path = root / "paired_bootstrap.csv"
    if boot_path.exists():
        boot = pd.read_csv(boot_path).set_index("method")
        a, b = boot.loc["lts_uncertainty"], boot.loc["query_mixed"]
        lines += ["", "A post-hoc paired bootstrap over test records estimated the 95% percentile interval "
                  f"for the mean F1 difference versus random as [{a.percentile_2_5:.3f}, {a.percentile_97_5:.3f}] "
                  f"for uncertainty and [{b.percentile_2_5:.3f}, {b.percentile_97_5:.3f}] for mixed search. "
                  "This analysis conditions on these trained models and one split, was not pre-registered, "
                  "does not adjust for multiple comparisons, and treats potentially related posts as independent. "
                  "It does not establish generalization to other datasets."]
    lines += ["", "The uncertainty and mixed-search variants performed better on average than the "
              "upstream sampler in this shared pipeline, while retrieving more reference positives in "
              "the sample. The result does not isolate every cause: class discovery, label quality and "
              "validation thresholding all matter. The standard deviations reflect sampling on one "
              "split and should not be read as confidence intervals.", "",
              "## Earlier rare-class experiments", "",
              "In an exploratory Reuters grain follow-up, targeted search with a validation-selected "
              "threshold reached precision, recall and F1 of 0.70 on a test set containing ten positive "
              "articles. The search runs selected the same records; the zero across-seed deviation is "
              "not evidence of reproducibility. In Emotions, mixed search with 400 labels reached mean "
              "precision 0.156, recall 0.291 and F1 0.200. Only the mixed method was evaluated at that "
              "budget. These follow-ups reused datasets and were refined after earlier results, so they "
              "are exploratory. See [paid follow-up](paid-followup.md) for audits, budgets and prompt "
              "changes.", "",
              "## Labeling effort and operational output", "",
              f"The locked comparison requested {usage['requested']} labels, made {usage['api_calls']} "
              f"paid model calls, reused {usage['cache_hits']} cached responses and incurred "
              f"${usage['cost_usd']:.4f} in model charges during that invocation. Cross-method cache "
              "reuse makes per-method incremental charges order-dependent. For a stand-alone query-mixed "
              "run, recorded responses averaged " +
              f"${cost[cost.method == 'query_mixed'].standalone_label_cost_usd.mean():.4f} for 200 labels. "
              "Extrapolating selected-example costs to all eligible records is only illustrative because "
              "selected texts may differ in length and content; it excludes reference-label acquisition, "
              "retries, and local compute.", "",
              f"The seed-0 query-mixed classifier was retrained using {deployment['usable_labels']} LLM "
              f"labels and produced predictions for {deployment['unlabeled_predictions']} remaining "
              "eligible records. The model, text and predictions are local in the ignored outputs "
              "directory, so source records are not redistributed in the repository.", ""]
    if ref_metrics.exists():
        ref = json.loads(ref_metrics.read_text())
        lines += ["## Adapted original-code reference", "",
                  f"A separate single run of the upstream LDA, Thompson sampler, BERT training and "
                  f"accept/reject loop selected {ref['selected_records']} records in {ref['completed_rounds']} "
                  f"rounds. Positive-class held-out precision was {ref['precision']:.3f}, recall "
                  f"{ref['recall']:.3f} and F1 {ref['f1']:.3f}. Resource constraints required 128-token "
                  "inputs, two epochs, smaller batches and disabled gradient clipping. We adapted the "
                  "wildlife labeler to this task, used MPS and shared cleaned input. The upstream "
                  "accept/reject metric is weighted validation F1. These changes and the single "
                  "seed and the shortfall against the shared pipeline's 200 labels make this an adapted reference, not a faithful full-compute replication or a "
                  "controlled sampling-only comparison. See [reference setup](upstream-reference.md).", ""]
    else:
        lines += ["## Original-code reference", "", "The adapted BERT reference did not complete or "
                  "has not yet been evaluated; it must not be reported as a completed original-LTS result.", ""]
    lines += ["## Qualitative label check", "", "An assistant reviewed ten blinded training-pool examples "
              "drawn from a disagreement-enriched sample. Nine had a clear judgment and one was unclear; "
              "three of the nine differed from their newsgroup reference labels. The study's LLM labeler "
              "agreed with the assistant on the nine decisive cases. This small, nonrepresentative, "
              "AI-led check illustrates the gap between newsgroup membership and the semantic prompt. "
              "It is not independent human review or a population-accuracy estimate. See "
              "[qualitative review](qualitative-review.md).", "",
              "## Limitations and next steps", "",
              "The locked study uses one task and one shared held-out split, so it is not a universal "
              "proof. Newsgroup category labels do not always correspond exactly to the semantic "
              "prompt. The previous emotion prompt was changed after label-audit inspection. The paid "
              "follow-up and original-code adaptation were not pre-registered as independent confirmation. "
              "Human review is pending; model/reference agreement is not a substitute. Additional "
              "external datasets, independent splits, verified labels, and a full-compute original LTS "
              "reproduction are needed before a broad scientific claim.", "",
              "## Reproducibility and references", "",
              "The [locked plan](confirmation-plan.md), dataset preparation, configurations, source "
              "checksums, result tables, audit metadata and costs are in this repository. Raw datasets, "
              "API responses, model weights and predictions remain local and are ignored by Git.", "",
              "- [Original LTS paper](https://dl.acm.org/doi/10.1145/3725256)",
              "- [VIDA-NYU/LTS source](https://github.com/VIDA-NYU/LTS)",
              "- [scikit-learn 20 Newsgroups dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html)",
              "- [Reuters R8 dataset source](https://www.kaggle.com/datasets/thedevastator/uncovering-financial-insights-with-the-reuters-2)",
              "- [Emotions dataset source](https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp)", ""]
    Path("docs/final-report.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote docs/final-report.md")


if __name__ == "__main__":
    main()
