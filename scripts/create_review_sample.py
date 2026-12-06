"""Create a reproducible, blinded human-review sample from one experiment.

Usage: python scripts/create_review_sample.py outputs/EXPERIMENT --size 40
The review CSV intentionally hides dataset and LLM labels. A separate key
file contains them for comparison after a person has completed the review.
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.size <= 0:
        parser.error("--size must be positive")
    files = sorted(args.run_dir.glob("labeled_*_seed*.csv"))
    if not files:
        parser.error("no labeled trajectory files found")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.dropna(subset=["llm_label"]).drop_duplicates(subset=["id"])
    if df.empty:
        parser.error("no usable LLM labels found")
    # Include disagreements when present; the remainder is a random sample.
    disagreements = df[df["llm_label"] != df["gold"]]
    selected = disagreements.sample(n=min(len(disagreements), args.size // 2), random_state=args.seed)
    remaining = df.drop(index=selected.index)
    extra = remaining.sample(n=min(len(remaining), args.size - len(selected)), random_state=args.seed)
    selected = pd.concat([selected, extra]).sample(frac=1, random_state=args.seed)
    key = selected[["id", "label", "gold", "llm_label"]].copy()
    review = selected[["id", "text"]].copy()
    review["reviewer_label"] = ""
    review["reviewer_notes"] = ""
    review.to_csv(args.run_dir / "manual_review.csv", index=False)
    key.to_csv(args.run_dir / "manual_review_key.csv", index=False)
    print(f"Created {len(review)} blinded examples in {args.run_dir / 'manual_review.csv'}")


if __name__ == "__main__":
    main()
