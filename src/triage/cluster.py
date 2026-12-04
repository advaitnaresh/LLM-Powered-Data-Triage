"""Group the unlabeled pool into clusters (the bandit arms for LTS).

The original LTS uses gensim LDA over tokenised titles and assigns each record
its dominant topic. We use scikit-learn's LDA over a bag-of-words, which is the
same model without the pinned gensim dependency. KMeans over TF-IDF is
provided as an alternative.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .config import ClusterConfig


def cluster_texts(texts: list[str], cfg: ClusterConfig) -> np.ndarray:
    """Return one cluster id per text, in [0, cfg.n_clusters)."""
    if cfg.method == "lda":
        vec = CountVectorizer(stop_words="english", max_features=cfg.max_features, min_df=2)
        X = vec.fit_transform(texts)
        lda = LatentDirichletAllocation(n_components=cfg.n_clusters, random_state=cfg.seed, learning_method="batch")
        return lda.fit_transform(X).argmax(axis=1)
    if cfg.method == "kmeans":
        vec = TfidfVectorizer(stop_words="english", max_features=cfg.max_features, sublinear_tf=True)
        X = vec.fit_transform(texts)
        return KMeans(n_clusters=cfg.n_clusters, random_state=cfg.seed, n_init=10).fit_predict(X)
    raise ValueError(f"Unknown cluster method '{cfg.method}'")
