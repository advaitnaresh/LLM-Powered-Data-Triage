"""Turn results.csv into a comparison table and an F1/recall-vs-budget plot."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

METRICS = ["test_f1", "test_precision", "test_recall", "n_gold_pos_in_sample", "llm_f1", "cost_usd"]


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in METRICS if c in results]
    g = results.groupby(["budget", "method"])[cols]
    table = g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
    return table.reset_index()


def plot(results: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for ax, metric in zip(axes, ["test_f1", "test_recall"]):
        for method, grp in results.groupby("method"):
            agg = grp.groupby("budget")[metric].agg(["mean", "std"]).fillna(0)
            ax.plot(agg.index, agg["mean"], marker="o", label=method)
            ax.fill_between(agg.index, (agg["mean"] - agg["std"]).clip(0, 1),
                            (agg["mean"] + agg["std"]).clip(0, 1), alpha=0.12)
        ax.set_ylim(0, 1)
        ax.set_xticks(sorted(results["budget"].unique()))
        ax.set_xlabel("Requested label budget")
        ax.set_ylabel(metric.replace("test_", "test ").replace("_", " "))
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Mean over seeds; shaded band is ±1 standard deviation, clipped to [0, 1]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(run_dir: str | Path) -> pd.DataFrame:
    run_dir = Path(run_dir)
    results = pd.read_csv(run_dir / "results.csv")
    table = summarize(results)
    table.to_csv(run_dir / "summary.csv", index=False)
    plot(results, run_dir / "budget_curves.png")
    return table
