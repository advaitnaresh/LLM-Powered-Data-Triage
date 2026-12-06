"""Dataset loading, cleaning, one-vs-rest task definition and splits.

Every loader returns a DataFrame with columns ``id``, ``text``, ``label``
(the original multi-class label as a string). ``make_task`` then turns that
into a binary one-vs-rest task with a ``gold`` column (0/1).

The ``gold`` column is ONLY used for evaluation (val/test) and for the
offline ``simulated`` labeler. Training labels come from the LLM.

Adding a new dataset = write a ``load_<name>(cfg) -> DataFrame`` function and
register it in ``LOADERS``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DatasetConfig, SplitConfig


# ---------------------------------------------------------------- loaders

def load_csv(cfg: DatasetConfig) -> pd.DataFrame:
    """Generic CSV / TSV loader with configurable text and label columns."""
    path = Path(cfg.path)
    sep = "\t" if path.suffix in {".tsv", ".txt"} else ","
    df = pd.read_csv(path, sep=sep)
    return df.rename(columns={cfg.text_column: "text", cfg.label_column: "label"})[["text", "label"]]


def load_r8(cfg: DatasetConfig) -> pd.DataFrame:
    """Reuters R8.

    Accepts either a single CSV (columns set via text_column / label_column)
    or a directory containing the common ``r8-train-all-terms.txt`` /
    ``r8-test-all-terms.txt`` files (``label<TAB>text`` per line). Train and
    test files are pooled; we make our own splits.
    """
    path = Path(cfg.path)
    if path.is_file():
        return load_csv(cfg)
    frames = []
    for f in sorted(path.glob("*.txt")):
        rows = [line.rstrip("\n").split("\t", 1) for line in f.open(encoding="utf-8", errors="replace")]
        frames.append(pd.DataFrame([r for r in rows if len(r) == 2], columns=["label", "text"]))
    for f in sorted(path.glob("*.csv")):
        frames.append(load_csv(DatasetConfig(**{**cfg.__dict__, "path": str(f)})))
    if not frames:
        raise FileNotFoundError(f"No R8 .txt/.csv files found in {path}")
    return pd.concat(frames, ignore_index=True)[["text", "label"]]


def load_emotions(cfg: DatasetConfig) -> pd.DataFrame:
    """Emotions dataset for NLP (Kaggle, praveengovi): ``text;label`` lines in
    train.txt / val.txt / test.txt. Accepts the directory or a single file."""
    path = Path(cfg.path)
    files = [path] if path.is_file() else sorted(path.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No Emotions .txt files found in {path}")
    rows = []
    for f in files:
        for line in f.open(encoding="utf-8", errors="replace"):
            text, sep, label = line.rstrip("\n").rpartition(";")
            if sep:
                rows.append((text, label))
    return pd.DataFrame(rows, columns=["text", "label"])


LOADERS: dict[str, Callable[[DatasetConfig], pd.DataFrame]] = {
    "csv": load_csv,
    "r8": load_r8,
    "emotions": load_emotions,
}


# ---------------------------------------------------------------- cleaning

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty and duplicate texts (keeping the first), normalise whitespace."""
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[(df["text"].str.len() > 0) & (df["label"].str.len() > 0)]
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    df.insert(0, "id", range(len(df)))
    return df


def load_dataset(cfg: DatasetConfig) -> pd.DataFrame:
    if cfg.name not in LOADERS:
        raise KeyError(f"Unknown dataset '{cfg.name}'. Registered: {sorted(LOADERS)}")
    return clean(LOADERS[cfg.name](cfg))


def class_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["label"].value_counts()
    return pd.DataFrame({"count": counts, "fraction": (counts / counts.sum()).round(4)})


# ---------------------------------------------------------------- task + splits

def make_task(df: pd.DataFrame, positive_label: str) -> pd.DataFrame:
    if positive_label not in set(df["label"]):
        raise ValueError(f"positive_label '{positive_label}' not in labels {sorted(set(df['label']))}")
    df = df.copy()
    df["gold"] = (df["label"] == positive_label).astype(int)
    return df


@dataclass
class Splits:
    pool: pd.DataFrame   # unlabeled pool LTS samples from (gold hidden from training)
    val: pd.DataFrame    # small verified set: LTS reward + model selection
    test: pd.DataFrame   # held-out evaluation, never touched during a run


def split(df: pd.DataFrame, cfg: SplitConfig, max_pool_size: int | None = None) -> Splits:
    rest, test = train_test_split(df, test_size=cfg.test_size, stratify=df["gold"], random_state=cfg.seed)
    pool, val = train_test_split(rest, test_size=cfg.val_size, stratify=rest["gold"], random_state=cfg.seed)
    if max_pool_size and len(pool) > max_pool_size:
        pool = pool.sample(n=max_pool_size, random_state=cfg.seed)
    return Splits(pool.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True))
