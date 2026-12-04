"""The small downstream classifier trained on LLM labels.

Baseline: TF-IDF + logistic regression (fast, CPU-only, deterministic), so
budget sweeps over many seeds are cheap. The original LTS fine-tunes
bert-base-uncased; a BERT classifier can be added behind the same interface
(``fit`` / ``predict_proba``) once the pipeline is validated.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


class TextClassifier:
    def __init__(self, seed: int = 0, class_weight: str | None = "balanced"):
        self.pipe = Pipeline([
            ("tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1, max_features=50000)),
            ("lr", LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=seed)),
        ])
        self.fitted = False

    def fit(self, texts: list[str], labels: list[int]) -> "TextClassifier":
        if len(set(labels)) < 2:
            raise ValueError("Need both classes to train")
        self.pipe.fit(texts, labels)
        self.fitted = True
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """P(positive) per text."""
        return self.pipe.predict_proba(texts)[:, 1]

    def predict(self, texts: list[str], threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(texts) >= threshold).astype(int)
