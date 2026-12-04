from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def binary_metrics(y_true, y_pred) -> dict[str, float]:
    """Metrics on the positive (rare) class, which is what triage cares about."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "pred_pos_rate": float(np.mean(y_pred)),
    }


def label_agreement(llm_labels, gold) -> dict[str, float]:
    """LLM label quality against gold (for analysis only, never fed back)."""
    m = binary_metrics(gold, llm_labels)
    return {f"llm_{k}": v for k, v in m.items() if k != "pred_pos_rate"}
