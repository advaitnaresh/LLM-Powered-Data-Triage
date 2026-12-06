"""Build a reproducible Markdown report from completed local study runs."""
from pathlib import Path

import pandas as pd

RUNS = ("r8_earn_local_study", "r8_grain_local_study", "emotions_surprise_local_study")


def main():
    root = Path("outputs")
    all_results = {}
    pieces = [
        "# LLM-powered data triage: exploratory study",
        "",
        "## Design",
        "Three one-versus-rest tasks use a local 4-bit Qwen3 model, a 1,000-record pool, "
        "K-means clusters, three sampling seeds and equal requested-label budgets of 20 and 40. "
        "Methods are random, cluster, LTS-inspired Thompson sampling, and its uncertainty extension. "
        "Training labels come from the model; reference labels are used for validation and testing.",
        "",
        "## Results",
        "",
        "Values are mean and sample standard deviation over three sampling seeds on the same "
        "held-out split. They are exploratory, not confidence intervals.",
    ]
    for name in RUNS:
        folder = root / name
        results = pd.read_csv(folder / "results.csv")
        all_results[name] = results
        required = {(method, seed, budget) for method in ("random", "cluster", "lts", "lts_uncertainty")
                    for seed in (0, 1, 2) for budget in (20, 40)}
        got = set(zip(results.method, results.seed, results.budget))
        if got != required or len(results) != len(required):
            raise ValueError(f"Incomplete or inconsistent results: {name}")
        split = pd.read_csv(folder / "split_pool.csv")
        stats = results.groupby(["budget", "method"])[["test_precision", "test_recall", "test_f1", "n_gold_pos_in_sample"]].agg(["mean", "std"])
        pieces += ["", f"### {name}", "", f"Pool: {len(split)} records, {int(split.gold.sum())} reference positives.", "",
                   "| Budget | Method | Precision | Recall | F1 | Positives sampled |",
                   "| --- | --- | --- | --- | --- | --- |"]
        for (budget, method), row in stats.iterrows():
            values = [f"{row[(metric, 'mean')]:.3f} ± {row[(metric, 'std')]:.3f}"
                      for metric in ("test_precision", "test_recall", "test_f1", "n_gold_pos_in_sample")]
            pieces.append(f"| {budget} | {method} | " + " | ".join(values) + " |")
        final = results[results.budget == 40].groupby("method")[["llm_f1", "n_labeled", "runtime_s"]].mean()
        pieces += ["", "At budget 40, the following are averages per trajectory. Label F1 measures "
                   "agreement with dataset labels on the selected sample, not independent human validation. "
                   "Runtime is affected by shared-cache hits and method order.", "",
                   "| Method | Label F1 | Usable labels | Runtime (s) |",
                   "| --- | --- | --- | --- |"]
        for method, row in final.iterrows():
            pieces.append(f"| {method} | {row.llm_f1:.3f} | {row.n_labeled:.1f} | {row.runtime_s:.1f} |")
    earn = all_results["r8_earn_local_study"]
    means = earn[earn.budget == 40].groupby("method").test_f1.mean()
    pieces += ["", "## Findings", "",
               f"On the common earnings task at 40 requests, mean F1 was {means['random']:.3f} for random sampling, "
               f"{means['lts']:.3f} for the LTS-inspired sampler, {means['cluster']:.3f} for cluster sampling, "
               f"and {means['lts_uncertainty']:.3f} for the uncertainty extension. With only three seeds "
               "on one split, these differences do not establish a reliable ranking.", ""]
    rare = pd.concat([all_results["r8_grain_local_study"], all_results["emotions_surprise_local_study"]])
    if (rare[rare.budget == 40].test_recall == 0).all():
        pieces += ["On grain and surprise at 40 requests, every method had zero held-out recall in each seed. "
                   "The uncertainty extension did not improve this outcome in the tested setup. This result "
                   "does not show that larger labeling budgets or other models cannot succeed.", ""]
    pieces += ["## Interpretation and limitations", "",
               "## Interpretation and limitations", "",
               "The methods share a fixed test split; seed variation does not measure uncertainty across datasets. "
               "Rare categories can be missed entirely at these small budgets. Performance should be interpreted "
               "alongside label agreement and human review, which is still pending. Pool and validation labels "
               "are dataset references and may contain errors or differ from the prompts. The original LTS code "
               "was not run as a baseline: this framework changes the clusterer, downstream classifier and "
               "acceptance loop. Do not infer superiority over the original implementation. Model use has no "
               "API fee but consumes local compute and electricity. See methodology.md for details.", ""]
    destination = Path("docs/local-study-report.md")
    destination.write_text("\n".join(pieces), encoding="utf-8")
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
