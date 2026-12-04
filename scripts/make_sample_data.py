"""Write a small synthetic, imbalanced text dataset for smoke tests.

    python scripts/make_sample_data.py data/sample/smoke.csv
"""

import random
import sys
from pathlib import Path

TOPICS = {
    "earnings": (0.08, ["profit", "quarter", "dividend", "earnings", "revenue", "net income", "per share"]),
    "trade": (0.22, ["tariff", "exports", "imports", "trade deficit", "customs", "quota"]),
    "crude": (0.25, ["oil", "barrel", "opec", "crude", "refinery", "pipeline"]),
    "grain": (0.45, ["wheat", "corn", "harvest", "grain", "soybean", "farmers"]),
}
FILLER = "the company said on monday that officials expect market conditions to change next year".split()


def main(out: str, n: int = 1500, seed: int = 0) -> None:
    rng = random.Random(seed)
    names, weights = zip(*[(k, v[0]) for k, v in TOPICS.items()])
    rows = []
    for i in range(n):
        label = rng.choices(names, weights)[0]
        words = rng.sample(FILLER, 8) + rng.choices(TOPICS[label][1], k=3)
        if rng.random() < 0.15:  # some cross-topic noise
            words += rng.choices(TOPICS[rng.choice(names)][1], k=1)
        rng.shuffle(words)
        rows.append((f"{' '.join(words)} ref{i}", label))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("text,label\n")
        f.writelines(f'"{t}",{l}\n' for t, l in rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sample/smoke.csv")
