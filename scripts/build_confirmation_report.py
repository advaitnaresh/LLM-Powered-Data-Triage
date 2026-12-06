"""Produce the locked Newsgroups report from completed experiment files."""
import json
from pathlib import Path

import pandas as pd


def main():
    run = Path("outputs/newsgroups_space_confirmation")
    config = json.loads((run / "config.json").read_text())
    results = pd.read_csv(run / "results.csv")
    expected = {(m, s, b) for m in config["methods"] for s in config["seeds"] for b in config["budgets"]}
    if len(results) != len(expected) or set(zip(results.method, results.seed, results.budget)) != expected:
        raise ValueError("Locked experiment is incomplete or has unexpected trajectories")
    final = results[results.budget == max(config["budgets"])]
    early = results[results.budget != max(config["budgets"])]
    if not early.test_f1.isna().all() or final.test_f1.isna().any():
        raise ValueError("The final-only holdout protocol was not followed")
    cost = pd.read_csv(run / "cost_analysis.csv")
    split = {name: pd.read_csv(run / f"split_{name}.csv") for name in ("pool", "val", "test")}
    usage = json.loads((run / "label_stats.json").read_text())
    export = json.loads((run / "triage_query_mixed_seed0/metadata.json").read_text())
    metrics = ["test_precision", "test_recall", "test_f1", "n_gold_pos_in_sample", "n_labeled"]
    grouped = final.groupby("method")[metrics].agg(["mean", "std"])
    lines = ["# Locked 20 Newsgroups follow-up", "",
             "The plan and code were committed before the held-out evaluation. The previously unused "
             "sci.space task comes from the benchmark training portion; the benchmark's original test "
             "portion was not used. Reference labels support validation, held-out evaluation and "
             "post-hoc sample-label agreement; they are not used for selecting examples or training. "
             "The downstream classifiers are trained on labels from GPT-4.1 Mini.", "",
             f"Pool: {len(split['pool'])} records ({int(split['pool'].gold.sum())} reference positives); "
             f"validation: {len(split['val'])} ({int(split['val'].gold.sum())} positives); "
             f"held-out: {len(split['test'])} ({int(split['test'].gold.sum())} positives).", "",
             "## Final-budget results", "", "Each method requested 200 labels. Values are mean ± sample "
             "standard deviation across three sampling seeds on the same test split, not confidence intervals.", "",
             "| Method | Precision | Recall | F1 | Reference positives selected | Usable labels |",
             "| --- | --- | --- | --- | --- | --- |"]
    for method, row in grouped.iterrows():
        vals = [f"{row[(m, 'mean')]:.3f} ± {row[(m, 'std')]:.3f}" for m in metrics]
        lines.append(f"| {method} | " + " | ".join(vals) + " |")
    lines += ["", "## Model-label agreement", "", "Agreement is measured against the benchmark's "
              "reference labels on the selected records. The samples differ by method and are not "
              "representative estimates of full-pool label quality; they are not human review.", "",
              "| Method | Label precision | Label recall | Label F1 |", "| --- | --- | --- | --- |"]
    for method, row in final.groupby("method")[["llm_precision", "llm_recall", "llm_f1"]].mean().iterrows():
        lines.append(f"| {method} | {row.llm_precision:.3f} | {row.llm_recall:.3f} | {row.llm_f1:.3f} |")
    lines += ["", "## Labeling effort and deployment", "",
              f"The comparison requested {usage['requested']} labels, made {usage['api_calls']} paid model "
              f"calls, reused {usage['cache_hits']} cached responses, and recorded ${usage['cost_usd']:.4f} "
              "in model charges in this invocation. Provider key usage includes other experiments and is "
              "the authoritative total. Some selections are shared between methods, making incremental "
              "costs order-dependent.", "",
              "| Method | Mean cost for 200 labels if paid separately | Illustrative cost to label all eligible non-evaluation records |",
              "| --- | --- | --- |"]
    for method, row in cost.groupby("method")[["standalone_label_cost_usd", "illustrative_cost_label_all_eligible_usd"]].mean().iterrows():
        lines.append(f"| {method} | ${row.standalone_label_cost_usd:.4f} | ${row.illustrative_cost_label_all_eligible_usd:.4f} |")
    means = final.groupby("method").test_f1.mean()
    if all(means[m] > means[b] for m in ("lts_uncertainty", "query_mixed") for b in ("random", "upstream_thompson")):
        finding = "The uncertainty and mixed-query extensions had higher average F1 than the upstream sampler and random sampling in this single split. "
    else:
        finding = "The table reports how the extensions compared with the baselines in this single split. "
    lines += ["", "The whole-pool figures extrapolate from selected samples and can be biased by "
              "selection and text length. They are not a measured full-dataset labeling bill, and exclude "
              "LLM retries, validation-label cost, and local compute. Costs and provider prices can change.", "",
              f"A query-mixed seed-0 classifier was rebuilt from {export['usable_labels']} LLM labels and "
              f"used to predict the {export['unlabeled_predictions']} remaining non-evaluation records, "
              "including those outside the capped sampling pool. It took "
              f"{export['train_seconds']:.3f} seconds to train and {export['prediction_seconds']:.3f} "
              "seconds for those predictions on this machine. The model and predictions remain local under "
              "the ignored output directory; using seed 0 is an example, not a selection of the best test run.", "",
              "## Interpretation and limitations", "", finding +
              "The upstream sampler itself was run from the pinned original source with prediction filtering "
              "off, but the classifier and reward loop were shared across methods. It is not a reproduction "
              "of original end-to-end BERT/LDA LTS. One split and three seeds do not prove generalization, "
              "and method selection on these results is post hoc. Newsgroup membership is an imperfect "
              "proxy for the semantic task prompt. Human review of model labels is still pending. "
              "An adapted original-BERT reference is tracked separately; see experiment status.", ""]
    reference = Path("outputs/upstream_reference_reduced")
    reference_metrics = reference / "holdout_metrics.json"
    if reference_metrics.exists():
        ref = json.loads(reference_metrics.read_text())
        info = json.loads((reference / "run_info.json").read_text())
        ref_usage = json.loads((reference / "label_stats.json").read_text())
        lines += ["## Adapted original-code reference", "",
                  f"The upstream LDA, Thompson sampling, BERT training and accept/reject loop completed "
                  f"{ref['completed_rounds']} rounds and selected {ref['selected_records']} records. "
                  f"On the same held-out set, positive-class precision was {ref['precision']:.3f}, "
                  f"recall {ref['recall']:.3f}, and F1 {ref['f1']:.3f}. This is one run; "
                  f"it made {ref_usage['api_calls']} model calls with {ref_usage['cache_hits']} cache hits "
                  f"and incurred ${ref_usage['cost_usd']:.4f} in model charges.", "",
                  f"The nominal budget was 200, but the source returned {ref['selected_records']} records "
                  "because it does not fill short cluster batches; the shared-pipeline methods used 200. "
                  "Consequently this is not an exact equal-label comparison.", "",
                  "Changes made for task compatibility and available hardware: " + ", ".join(info["adaptations"]) + ". "
                  "Input preprocessing also differs from the wildlife example. The original accept/reject "
                  "decision uses weighted validation F1, not the positive-class F1 reported above. "
                  "These changes, one seed, and post-hoc design mean this is not a faithful replication "
                  "or a controlled sampling-only comparison.", ""]
    bootstrap_path = run / "paired_bootstrap.csv"
    if bootstrap_path.exists():
        bootstrap = pd.read_csv(bootstrap_path)
        lines += ["## Post-hoc paired bootstrap", "",
                  "The following 95% percentile intervals resample held-out records together across "
                  "methods, then average the three seed-level F1 scores. They are conditional on the "
                  "fitted models and this single split, do not account for prompt or method selection, "
                  "and assume records are independent despite possible related posts. This analysis "
                  "was added after seeing results and is exploratory.", "",
                  "| Method | Mean F1 difference versus random | 95% percentile interval |",
                  "| --- | --- | --- |"]
        for row in bootstrap.itertuples():
            lines.append(f"| {row.method} | {row.mean_f1_difference:.3f} | "
                         f"[{row.percentile_2_5:.3f}, {row.percentile_97_5:.3f}] |")
        lines.append("")
    if Path("docs/qualitative-review.md").exists():
        lines += ["## Qualitative label check", "", "An assistant, not a human, reviewed ten blinded "
                  "training-pool records from a disagreement-enriched sample. Nine had a clear judgment; "
                  "the LLM agreed with those nine, while three differed from their newsgroup reference "
                  "labels. One record was unclear. The small, nonrepresentative review illustrates that "
                  "group membership and semantic relevance can disagree; it is not an accuracy estimate "
                  "or independent human validation. See [qualitative review](../../docs/qualitative-review.md).", ""]
    lines += ["## References", "", "- [Original LTS paper](https://dl.acm.org/doi/10.1145/3725256)",
              "- [VIDA-NYU/LTS source](https://github.com/VIDA-NYU/LTS)",
              "- [scikit-learn 20 Newsgroups documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html)",
              "- [GPT-4.1 Mini on OpenRouter](https://openrouter.ai/openai/gpt-4.1-mini)", ""]
    out = run / "confirmation-report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
