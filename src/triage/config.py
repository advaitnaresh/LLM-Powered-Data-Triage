"""Experiment configuration, loaded from YAML.

One YAML file = one dataset + one one-vs-rest task + the shared experiment
settings. Every method in `experiment.methods` is run with the same label
budget so comparisons are fair.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DatasetConfig:
    name: str                      # registry key in triage.data.LOADERS: "r8", "emotions", "csv"
    path: str                      # file or directory with the raw data
    positive_label: str            # one-vs-rest target, e.g. "earn" or "surprise"
    text_column: str = "text"      # for csv-style loaders
    label_column: str = "label"
    max_pool_size: int | None = None  # subsample the unlabeled pool (pilot runs)
    exclude_ids_path: str | None = None  # IDs reserved for prior label/prompt audits


@dataclass
class SplitConfig:
    val_size: int = 300            # small gold set: LTS reward signal + model selection
    test_size: float = 0.2         # held-out gold set, never used for training or rewards
    seed: int = 0


@dataclass
class ClusterConfig:
    method: str = "lda"            # "lda" (as in original LTS) or "kmeans"
    n_clusters: int = 10
    max_features: int = 20000
    seed: int = 0


@dataclass
class SamplerConfig:
    # Thompson-sampling hyperparameters (defaults match VIDA-NYU/LTS)
    alpha: float = 0.5
    beta: float = 0.5
    decay: float = 0.99
    reward: str = "val_metric"     # "val_metric" (original) or "positive_rate"
    reward_metric: str = "f1"
    # original LTS: once a classifier exists, split each batch half predicted-pos / half predicted-neg
    split_by_prediction: bool = True


@dataclass
class LabelerConfig:
    backend: str = "mlx"           # local Apple Silicon; also "claude" or "simulated"
    model: str = "data/raw/models/qwen3-4b"
    effort: str = "low"
    max_tokens: int = 1024
    use_fallbacks: bool = True     # server-side refusal fallbacks
    prompt: str = "default"        # key in triage.prompts.PROMPTS, or a path to a .txt template
    task_description: str = ""     # injected into the prompt: what counts as positive
    cache_path: str = "outputs/llm_cache.jsonl"
    concurrency: int = 8
    simulated_noise: float = 0.0   # only for backend == "simulated"
    input_price_per_million: float | None = None
    output_price_per_million: float | None = None


@dataclass
class ExperimentConfig:
    name: str
    dataset: DatasetConfig
    split: SplitConfig = field(default_factory=SplitConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    labeler: LabelerConfig = field(default_factory=LabelerConfig)
    methods: list[str] = field(default_factory=lambda: ["random", "cluster", "lts"])
    budgets: list[int] = field(default_factory=lambda: [100, 200, 400])
    batch_size: int = 20
    threshold_mode: str = "fixed"  # fixed 0.5, or validation_f1
    holdout_final_only: bool = False
    seeds: list[int] = field(default_factory=lambda: [0])
    output_dir: str = "outputs"


_SECTIONS = {
    "dataset": DatasetConfig, "split": SplitConfig, "cluster": ClusterConfig,
    "sampler": SamplerConfig, "labeler": LabelerConfig,
}


def _build(cls: type, data: dict[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    kwargs = {}
    for key, value in (data or {}).items():
        if key not in known:
            raise ValueError(f"Unknown config key '{key}' for {cls.__name__}")
        sub = _SECTIONS.get(key) if cls is ExperimentConfig else None
        kwargs[key] = _build(sub, value) if sub else value
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path) as f:
        data = yaml.safe_load(f)
    cfg = _build(ExperimentConfig, data)
    if not cfg.budgets or any(not isinstance(b, int) or b <= 0 for b in cfg.budgets) or len(set(cfg.budgets)) != len(cfg.budgets):
        raise ValueError("budgets must be unique positive integers")
    if cfg.batch_size <= 0 or not cfg.methods or not cfg.seeds:
        raise ValueError("batch_size must be positive; methods and seeds must be nonempty")
    if cfg.threshold_mode not in {"fixed", "validation_f1"}:
        raise ValueError("threshold_mode must be fixed or validation_f1")
    if cfg.labeler.concurrency <= 0:
        raise ValueError("labeler.concurrency must be positive")
    prices = (cfg.labeler.input_price_per_million, cfg.labeler.output_price_per_million)
    if (prices[0] is None) != (prices[1] is None) or any(p is not None and p < 0 for p in prices):
        raise ValueError("Specify both nonnegative labeler prices, or neither")
    return cfg
