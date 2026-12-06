"""Evaluate a paid labeler on an intentionally enriched reference sample.

This audit is separate from classifier training. It uses pool reference labels
only to select and evaluate records, never in the model prompt. Its balanced
sampling is not representative of prevalence or population precision.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from triage.config import load_config
from triage.labeling import make_labeler
from triage.metrics import binary_metrics
from triage.pipeline import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--positive", type=int, default=20)
    parser.add_argument("--negative", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-audit", type=Path, help="labels.csv from an earlier audit to exclude")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.labeler.backend != "openrouter_paid":
        raise ValueError("Audit expects the guarded paid backend")
    pool = prepare(cfg).pool
    if args.exclude_audit:
        prior_ids = set(pd.read_csv(args.exclude_audit)["id"])
        pool = pool[~pool.id.isin(prior_ids)]
    parts = []
    for label, count in ((1, args.positive), (0, args.negative)):
        rows = pool[pool.gold == label]
        parts.append(rows.sample(n=min(count, len(rows)), random_state=args.seed))
    sample = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    out = Path(cfg.output_dir) / (cfg.name + "_label_audit")
    out.mkdir(parents=True, exist_ok=True)
    labeler = make_labeler(cfg.labeler)
    results = []
    for offset in range(0, len(sample), 10):
        batch = sample.iloc[offset:offset + 10]
        labels = labeler.label(batch.text.tolist())
        results.extend({"id": row.id, "gold": row.gold, "llm_label": label}
                       for row, label in zip(batch.itertuples(), labels))
        # Preserve each completed batch on interruption.
        pd.DataFrame(results).to_csv(out / "labels.csv", index=False)
        (out / "stats.json").write_text(json.dumps(labeler.stats.as_dict(), indent=2))
    evaluated = pd.DataFrame(results).dropna(subset=["llm_label"])
    metrics = binary_metrics(evaluated.gold, evaluated.llm_label)
    metrics.update({"sampled": len(results), "usable": len(evaluated),
                    "reference_positive": int(evaluated.gold.sum()),
                    "cost_usd": labeler.stats.cost_usd})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
