"""Train a final small classifier from saved LLM labels and triage the pool."""
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from .classifier import TextClassifier
from .config import DatasetConfig
from .data import load_dataset


def export_trajectory(run_dir: str | Path, method: str, seed: int) -> Path:
    root = Path(run_dir)
    pool = pd.read_csv(root / "split_pool.csv")
    val = pd.read_csv(root / "split_val.csv")
    test = pd.read_csv(root / "split_test.csv")
    config = json.loads((root / "config.json").read_text())
    dataset_cfg = DatasetConfig(**config["dataset"])
    dataset = load_dataset(dataset_cfg)
    if dataset_cfg.exclude_ids_path:
        reserved = pd.read_csv(dataset_cfg.exclude_ids_path)
        dataset = dataset[~dataset.id.isin(reserved.id)]
    labeled = pd.read_csv(root / f"labeled_{method}_seed{seed}.csv")
    results = pd.read_csv(root / "results.csv")
    trajectory = results[(results.method == method) & (results.seed == seed)].sort_values("budget")
    if trajectory.empty:
        raise ValueError("No matching completed trajectory")
    if not pool.id.is_unique or not labeled.id.is_unique or not set(labeled.id).issubset(set(pool.id)):
        raise ValueError("Pool and labeled record IDs are inconsistent")
    stored = pd.concat([pool[["id", "text"]], val[["id", "text"]], test[["id", "text"]]])
    if not stored.id.is_unique:
        raise ValueError("Saved splits overlap")
    source = dataset.set_index("id")["text"]
    if not set(stored.id).issubset(source.index) or any(source.loc[row.id] != row.text for row in stored.itertuples()):
        raise ValueError("The dataset does not match the saved experiment splits")
    usable = labeled.dropna(subset=["llm_label"])
    if not set(usable.llm_label).issubset({0, 1}):
        raise ValueError("LLM labels must be binary")
    if usable.llm_label.nunique() != 2:
        raise ValueError("Cannot train a classifier until the LLM-labeled sample contains both classes")
    start = time.perf_counter()
    model = TextClassifier(seed=seed).fit(usable.text.tolist(), usable.llm_label.astype(int).tolist())
    train_seconds = time.perf_counter() - start
    # Include records omitted by a pilot pool cap, but never validation,
    # held-out, reserved, or previously requested examples.
    blocked = set(labeled.id) | set(val.id) | set(test.id)
    remaining = dataset[~dataset.id.isin(blocked)]
    start = time.perf_counter()
    probabilities = model.predict_proba(remaining.text.tolist()) if len(remaining) else np.array([])
    prediction_seconds = time.perf_counter() - start
    threshold = float(trajectory.iloc[-1].decision_threshold)
    output = root / f"triage_{method}_seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": model, "threshold": threshold}, output / "classifier.joblib")
    pd.DataFrame({"id": remaining.id.to_numpy(), "text": remaining.text.to_numpy(), "probability": probabilities,
                  "predicted_relevant": (probabilities >= threshold).astype(int)}).to_csv(output / "predictions.csv", index=False)
    (output / "metadata.json").write_text(json.dumps({"method": method, "seed": seed,
        "requested_labels": int(trajectory.iloc[-1].budget), "usable_labels": len(usable),
        "threshold": threshold, "unlabeled_predictions": len(remaining),
        "train_seconds": train_seconds, "prediction_seconds": prediction_seconds}, indent=2))
    return output
