"""Summarize completed paid experiments; no source texts are exported."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--audit-dir", type=Path)
    args = parser.parse_args()
    results = pd.read_csv(args.run_dir / "results.csv")
    config = json.loads((args.run_dir / "config.json").read_text())
    expected = {(m, s, b) for m in config["methods"] for s in config["seeds"] for b in config["budgets"]}
    got = set(zip(results.method, results.seed, results.budget))
    if got != expected or len(results) != len(expected):
        raise ValueError("Study is incomplete or has unexpected methods, seeds or budgets")
    pool = pd.read_csv(args.run_dir / "split_pool.csv")
    validation = pd.read_csv(args.run_dir / "split_val.csv")
    test = pd.read_csv(args.run_dir / "split_test.csv")
    comparison = ("All methods have equal requested-label budgets. " if len(config["methods"]) > 1
                  else "Only one method was run here, so this is not an equal-budget comparison with other methods. ")
    lines = ["# Paid-model rare-class experiment", "",
             "Exploratory study using GPT-4.1 Mini and three sampling seeds, with one fixed split. "
             + comparison + "The query method ranks the pool by "
             "TF-IDF similarity to the task description; query_mixed combines high-scoring records with "
             "random samples. Neither uses reference labels to rank records.", "",
             f"Decision-threshold mode: {config.get('threshold_mode', 'fixed')}. "
             "Validation-F1 mode chooses thresholds using validation labels only. This follow-up was "
             "designed after observing earlier held-out results, so it remains exploratory, not a pristine confirmation.", "",
             f"Pool: {len(pool)} records, {int(pool.gold.sum())} reference positives. "
             f"Validation: {len(validation)} records, {int(validation.gold.sum())} positives. "
             f"Test: {len(test)} records, {int(test.gold.sum())} positives.", "",
             "## Results", "", "Mean ± sample standard deviation across seeds; not confidence intervals.", "",
             "| Budget | Method | Precision | Recall | F1 | Reference positives selected |",
             "| --- | --- | --- | --- | --- | --- |"]
    if config["dataset"].get("exclude_ids_path"):
        lines.insert(4, f"Records in `{config['dataset']['exclude_ids_path']}` were excluded before splitting "
                     "because they appeared in prompt-development or audit samples. This changes the "
                     "dataset prevalence; prior studies still used the same underlying dataset.")
    columns = ["test_precision", "test_recall", "test_f1", "n_gold_pos_in_sample"]
    for (budget, method), row in results.groupby(["budget", "method"])[columns].agg(["mean", "std"]).iterrows():
        values = [f"{row[(c, 'mean')]:.3f} ± {row[(c, 'std')]:.3f}" for c in columns]
        lines.append(f"| {budget} | {method} | " + " | ".join(values) + " |")
    usage = json.loads((args.run_dir / "label_stats.json").read_text())
    fewer = results[results.n_labeled < results.budget]
    lines += ["", "## Labeling effort", "", f"This invocation requested {usage['requested']} labels, "
              f"made {usage['api_calls']} paid model calls, reused {usage['cache_hits']} cached responses, "
              f"and recorded ${usage['cost_usd']:.4f} in model charges. "
              f"Across {len(fewer)} result rows, usable labels were fewer than requested; "
              f"the invocation recorded {usage['parse_errors']} parsing failures and {usage['refusals']} refusals. "
              "Previous runs, probes and the audit "
              "are separate; the provider key's usage is authoritative for total spending."]
    if args.audit_dir:
        audit = json.loads((args.audit_dir / "metrics.json").read_text())
        lines += ["", "## Label audit", "", f"The model labeled {audit['usable']} records in an enriched "
                  f"reference sample containing {audit['reference_positive']} positives. Against those "
                  f"dataset labels, precision was {audit['precision']:.3f}, recall {audit['recall']:.3f}, "
                  f"and F1 {audit['f1']:.3f}; audit model charges were ${audit['cost_usd']:.4f}. "
                  "This intentionally enriched sample is not representative of prevalence, and dataset "
                  "labels do not replace independent human review."]
    lines += ["", "## Limitations", "", "The LTS method is an approximation and is not a reproduction "
              "of the original end-to-end implementation. The validation and test sets contain very few "
              "positive cases; small differences are unstable. A single split and three seeds cannot "
              "establish generalization. Query selection can be identical across seeds, so seeds do not "
              "necessarily provide independent repetitions. Pool reference labels are used only for evaluation and the audit, "
              "not for model training or query ranking. Independent human review remains pending.", ""]
    target = args.run_dir / "report.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
