"""The experiment loop: sample -> LLM label -> train -> evaluate -> reward.

For each (seed, method) we run one labeling trajectory up to the largest
budget and snapshot test metrics every time the number of requested labels
reaches a budget in ``cfg.budgets``. All methods share the same pool,
clusters, val/test sets and LLM cache, so comparisons are at equal budget.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_curve

from .classifier import TextClassifier
from .cluster import cluster_texts
from .config import ExperimentConfig
from .data import Splits, load_dataset, make_task, split
from .labeling import Labeler, make_labeler
from .metrics import binary_metrics, label_agreement
from .samplers import SampleContext, make_sampler


def prepare(cfg: ExperimentConfig) -> Splits:
    df = make_task(load_dataset(cfg.dataset), cfg.dataset.positive_label)
    if cfg.dataset.exclude_ids_path:
        reserved = pd.read_csv(cfg.dataset.exclude_ids_path)
        if "id" not in reserved.columns or reserved["id"].isna().any():
            raise ValueError("exclude_ids_path must contain non-empty id values")
        if not set(reserved["id"]).issubset(set(df["id"])):
            raise ValueError("Reserved IDs do not match the cleaned dataset")
        df = df[~df["id"].isin(reserved["id"])].copy()
    return split(df, cfg.split, cfg.dataset.max_pool_size)


def _reward(cfg: ExperimentConfig, prev_val: float, new_val: float, batch_labels: list[int], prior_pos_rate: float) -> float:
    if cfg.sampler.reward == "val_metric":
        return new_val - prev_val
    if cfg.sampler.reward == "positive_rate":
        return (np.mean(batch_labels) if batch_labels else 0.0) - prior_pos_rate
    raise ValueError(f"Unknown reward '{cfg.sampler.reward}'")


def validation_threshold(clf: TextClassifier, validation: pd.DataFrame) -> float:
    """Select a threshold using validation labels only, never held-out labels."""
    if validation["gold"].nunique() < 2:
        return 0.5
    probabilities = clf.predict_proba(validation["text"].tolist())
    precision, recall, thresholds = precision_recall_curve(validation["gold"], probabilities)
    denom = precision[:-1] + recall[:-1]
    scores = np.divide(2 * precision[:-1] * recall[:-1], denom,
                       out=np.zeros_like(denom), where=denom != 0)
    return float(thresholds[int(np.argmax(scores))]) if len(thresholds) else 0.5


def run_trajectory(
    cfg: ExperimentConfig, splits: Splits, clusters: np.ndarray, method: str, seed: int, labeler: Labeler,
) -> tuple[list[dict], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    pool = splits.pool
    texts = pool["text"].tolist()
    query_scores = None
    if method in {"query", "query_mixed"}:
        if not cfg.labeler.task_description:
            raise ValueError("query sampling requires labeler.task_description")
        vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, max_features=50000)
        vectors = vectorizer.fit_transform(texts + [cfg.labeler.task_description])
        query_scores = (vectors[:-1] @ vectors[-1].T).toarray().ravel()
    sampler = make_sampler(method, int(clusters.max()) + 1, cfg.sampler)
    available = np.ones(len(pool), dtype=bool)
    labeled_idx: list[int] = []
    selected_idx: list[int] = []
    selected_labels: list[int | None] = []
    llm_labels: list[int] = []
    clf: TextClassifier | None = None
    prev_val = 0.0
    threshold = 0.5
    requested = 0
    budgets = sorted(cfg.budgets)
    rows: list[dict] = []
    stats0 = labeler.stats.as_dict()
    t0 = time.time()

    while budgets and requested < budgets[-1] and available.any():
        next_budget = next(b for b in budgets if b > requested)
        n = min(cfg.batch_size, next_budget - requested)
        ctx = SampleContext(texts, clusters, available, clf, rng, query_scores)
        idx, arm = sampler.select(n, ctx)
        available[idx] = False
        requested += len(idx)

        labels = labeler.label([texts[i] for i in idx], pool["gold"].iloc[idx].tolist())
        selected_idx.extend(idx.tolist())
        selected_labels.extend(labels)
        kept = [(i, y) for i, y in zip(idx, labels) if y is not None]
        prior_pos_rate = float(np.mean(llm_labels)) if llm_labels else 0.0
        labeled_idx += [i for i, _ in kept]
        llm_labels += [y for _, y in kept]

        val_metric = prev_val
        if len(set(llm_labels)) == 2:
            clf = TextClassifier(seed=seed).fit([texts[i] for i in labeled_idx], llm_labels)
            threshold = validation_threshold(clf, splits.val) if cfg.threshold_mode == "validation_f1" else 0.5
            val_metric = binary_metrics(splits.val["gold"], clf.predict(splits.val["text"].tolist(), threshold))[cfg.sampler.reward_metric]
        sampler.update(arm, _reward(cfg, prev_val, val_metric, [y for _, y in kept], prior_pos_rate))
        prev_val = val_metric

        if requested in budgets:
            if cfg.holdout_final_only and requested != budgets[-1]:
                test = {key: None for key in ("precision", "recall", "f1", "accuracy", "pred_pos_rate")}
            elif clf is not None:
                test = binary_metrics(splits.test["gold"], clf.predict(splits.test["text"].tolist(), threshold))
            else:  # only one class seen so far: predict all-negative
                test = binary_metrics(splits.test["gold"], np.zeros(len(splits.test), dtype=int))
            stats = labeler.stats.as_dict()
            rows.append({
                "method": method, "seed": seed, "budget": requested,
                "n_labeled": len(llm_labels), "n_llm_pos": int(np.sum(llm_labels)),
                "decision_threshold": threshold,
                "n_gold_pos_in_sample": int(pool["gold"].iloc[labeled_idx].sum()),
                f"val_{cfg.sampler.reward_metric}": val_metric,
                **{f"test_{k}": v for k, v in test.items()},
                **label_agreement(llm_labels, pool["gold"].iloc[labeled_idx].tolist()),
                "api_calls": stats["api_calls"] - stats0["api_calls"],
                "cost_usd": (round(stats["cost_usd"] - stats0["cost_usd"], 6)
                             if cfg.labeler.backend in {"simulated", "mlx", "openrouter", "openrouter_paid"} or cfg.labeler.input_price_per_million is not None else None),
                "cache_hits": stats["cache_hits"] - stats0["cache_hits"],
                "input_tokens": stats["input_tokens"] - stats0["input_tokens"],
                "output_tokens": stats["output_tokens"] - stats0["output_tokens"],
                "runtime_s": round(time.time() - t0, 2),
            })

    labeled = pool.iloc[selected_idx][["id", "text", "label", "gold"]].assign(llm_label=selected_labels)
    labeled["cluster"] = clusters[selected_idx]
    return rows, labeled


def run_experiment(cfg: ExperimentConfig) -> pd.DataFrame:
    out = Path(cfg.output_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    splits = prepare(cfg)
    if max(cfg.budgets) > len(splits.pool):
        raise ValueError(f"Largest budget exceeds pool size ({len(splits.pool)})")
    if cfg.cluster.n_clusters > len(splits.pool):
        raise ValueError("n_clusters exceeds pool size")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    for name, frame in (("pool", splits.pool), ("val", splits.val), ("test", splits.test)):
        frame.to_csv(out / f"split_{name}.csv", index=False)
    print(f"[{cfg.name}] pool={len(splits.pool)} val={len(splits.val)} test={len(splits.test)} "
          f"pos_rate={splits.pool['gold'].mean():.3f}")
    clusters = cluster_texts(splits.pool["text"].tolist(), cfg.cluster)
    labeler = make_labeler(cfg.labeler)

    all_rows = []
    for seed in cfg.seeds:
        for method in cfg.methods:
            rows, labeled = run_trajectory(cfg, splits, clusters, method, seed, labeler)
            labeled.to_csv(out / f"labeled_{method}_seed{seed}.csv", index=False)
            for r in rows:
                f1 = f"{r['test_f1']:.3f}" if r["test_f1"] is not None else "held"
                recall = f"{r['test_recall']:.3f}" if r["test_recall"] is not None else "held"
                print(f"  {method:16s} seed={seed} budget={r['budget']:5d} "
                      f"test_f1={f1} recall={recall} cost={r['cost_usd']}")
            all_rows += rows
            # Persist each completed trajectory so long, quota-limited runs
            # retain their results if a later trajectory fails or is stopped.
            pd.DataFrame(all_rows).to_csv(out / "results.csv", index=False)
            (out / "label_stats.json").write_text(json.dumps(labeler.stats.as_dict(), indent=2))

    results = pd.DataFrame(all_rows)
    results.to_csv(out / "results.csv", index=False)
    (out / "label_stats.json").write_text(json.dumps(labeler.stats.as_dict(), indent=2))
    return results
