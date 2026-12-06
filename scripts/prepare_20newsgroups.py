"""Download the 20 Newsgroups training portion and prepare an independent task.

Only the benchmark's training subset is used. A separate held-out evaluation
split is made by the triage pipeline. Dataset labels are never training labels.
"""
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_20newsgroups


def main():
    root = Path("data/raw/20newsgroups")
    root.mkdir(parents=True, exist_ok=True)
    dataset = fetch_20newsgroups(data_home=str(root / "cache"), subset="train",
                                 shuffle=False, remove=("headers", "footers", "quotes"))
    frame = pd.DataFrame({"text": [text[:4000] for text in dataset.data],
                          "label": [dataset.target_names[int(i)] for i in dataset.target]})
    frame.to_csv(root / "train.csv", index=False)
    print(f"Saved {len(frame)} raw records to {root / 'train.csv'}")


if __name__ == "__main__":
    main()
