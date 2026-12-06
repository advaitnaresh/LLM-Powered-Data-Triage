"""Post-hoc paired test-record bootstrap for the fixed Newsgroups holdout.

This is conditional on one split, the fitted models and the observed records;
it does not capture dataset-split, sampling-seed or prompt-development uncertainty.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.classifier import TextClassifier
from triage.metrics import binary_metrics


def main():
    root = Path("outputs/newsgroups_space_confirmation")
    config = json.loads((root / "config.json").read_text())
    results = pd.read_csv(root / "results.csv")
    test = pd.read_csv(root / "split_test.csv")
    truth = test.gold.to_numpy(dtype=bool)
    predictions = {}
    for method in config["methods"]:
        predictions[method] = []
        for seed in config["seeds"]:
            selected = pd.read_csv(root / f"labeled_{method}_seed{seed}.csv").dropna(subset=["llm_label"])
            row = results[(results.method == method) & (results.seed == seed) & (results.budget == 200)].iloc[0]
            if selected.llm_label.nunique() < 2:
                predicted = np.zeros(len(test), dtype=bool)
            else:
                clf = TextClassifier(seed=seed).fit(selected.text.tolist(), selected.llm_label.astype(int).tolist())
                predicted = clf.predict(test.text.tolist(), threshold=float(row.decision_threshold)).astype(bool)
            actual = binary_metrics(truth, predicted)["f1"]
            if abs(actual - row.test_f1) > 1e-9:
                raise ValueError(f"Reconstructed prediction mismatch for {method}, seed {seed}")
            predictions[method].append(predicted)
    # The same bootstrap resamples are used for every method and seed.
    indices = np.random.default_rng(20261205).integers(0, len(test), size=(2000, len(test)))
    sampled_truth = truth[indices]
    f1 = {}
    for method, choices in predictions.items():
        seed_scores = []
        for predicted in choices:
            sampled_predictions = predicted[indices]
            tp = (sampled_truth & sampled_predictions).sum(axis=1)
            fp = (~sampled_truth & sampled_predictions).sum(axis=1)
            fn = (sampled_truth & ~sampled_predictions).sum(axis=1)
            denom = 2 * tp + fp + fn
            seed_scores.append(np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom != 0))
        f1[method] = np.mean(seed_scores, axis=0)
    output = []
    for method in config["methods"]:
        if method == "random":
            continue
        delta = f1[method] - f1["random"]
        output.append({"method": method, "baseline": "random", "mean_f1_difference": float(delta.mean()),
                       "percentile_2_5": float(np.quantile(delta, 0.025)),
                       "percentile_97_5": float(np.quantile(delta, 0.975)), "bootstrap_samples": len(delta)})
    target = root / "paired_bootstrap.csv"
    pd.DataFrame(output).to_csv(target, index=False)
    print(f"Wrote {target}; post-hoc, conditional on one split and these fitted models.")


if __name__ == "__main__":
    main()
