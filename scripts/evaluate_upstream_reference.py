"""Evaluate a completed reduced-compute upstream BERT run on the locked holdout."""
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import torch
from transformers import BertForSequenceClassification, BertTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triage.config import load_config
from triage.metrics import binary_metrics
from triage.pipeline import prepare


def main():
    run = ROOT / "outputs/upstream_reference_reduced"
    logs = json.loads((run / "pool_model_results.json").read_text())
    rounds = sum(len(v) for v in logs.values())
    if rounds != 10:
        raise RuntimeError(f"Upstream reference completed {rounds} of 10 rounds; refusing final evaluation")
    candidates = []
    for path in (run / "models").glob("fine_tunned_*_bandit_*"):
        match = re.match(r"fine_tunned_(\d+)_bandit_", path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise RuntimeError("No accepted upstream BERT checkpoint found")
    step, checkpoint = max(candidates)
    config = load_config(ROOT / "configs/newsgroups_space_confirmation.yaml")
    data = prepare(config).test
    expected = pd.read_csv(ROOT / "outputs/newsgroups_space_confirmation/split_test.csv")
    if data.id.tolist() != expected.id.tolist():
        raise RuntimeError("Holdout IDs do not match the locked experiment")
    tokenizer = BertTokenizer.from_pretrained(ROOT / "data/raw/models/bert-base-uncased", local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    predictions = []
    with torch.no_grad():
        for offset in range(0, len(data), 16):
            inputs = tokenizer(data.text.iloc[offset:offset + 16].tolist(), padding="max_length",
                               truncation=True, max_length=128, return_tensors="pt")
            result = model(**{k: v.to(device) for k, v in inputs.items()})
            predictions.extend(result.logits.argmax(dim=-1).cpu().numpy().tolist())
    metrics = binary_metrics(data.gold, np.array(predictions))
    metrics.update({"holdout_records": len(data), "holdout_positive": int(data.gold.sum()),
                    "completed_rounds": rounds, "final_accepted_round": step,
                    "selected_records": len((run / "selected_ids.txt").read_text().splitlines())})
    (run / "holdout_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
