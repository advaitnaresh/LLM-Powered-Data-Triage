"""Estimate label-only cost from recorded provider usage without new calls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage import prompts
from triage.labeling import ResponseCache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.run_dir / "config.json").read_text())
    labeler = cfg["labeler"]
    if labeler["backend"] != "openrouter_paid":
        raise ValueError("This analysis requires paid OpenRouter response costs")
    cache = ResponseCache(labeler["cache_path"])
    template = prompts.get_template(labeler["prompt"])
    pool_size = len(pd.read_csv(args.run_dir / "split_pool.csv"))
    deployment = json.loads((args.run_dir / "triage_query_mixed_seed0/metadata.json").read_text())
    eligible_size = deployment["unlabeled_predictions"] + deployment["requested_labels"]
    outputs = []
    for path in sorted(args.run_dir.glob("labeled_*_seed*.csv")):
        method, seed = path.stem.removeprefix("labeled_").rsplit("_seed", 1)
        frame = pd.read_csv(path).dropna(subset=["llm_label"])
        costs, input_tokens, output_tokens = [], [], []
        for text in frame.text:
            prompt = prompts.render(template, labeler["task_description"], text)
            rec = cache.get(ResponseCache.key(labeler["model"], prompt))
            if not rec or "cost_usd" not in rec:
                raise ValueError(f"Missing recorded response cost for {path.name}")
            costs.append(rec["cost_usd"])
            input_tokens.append(rec["input_tokens"])
            output_tokens.append(rec["output_tokens"])
        outputs.append({"method": method, "seed": int(seed), "labels": len(costs),
                        "standalone_label_cost_usd": float(np.sum(costs)),
                        "mean_input_tokens": float(np.mean(input_tokens)),
                        "mean_output_tokens": float(np.mean(output_tokens)),
                        "illustrative_cost_label_entire_pool_usd": float(np.mean(costs) * pool_size),
                        "illustrative_cost_label_all_eligible_usd": float(np.mean(costs) * eligible_size),
                        "eligible_records": eligible_size})
    out = args.run_dir / "cost_analysis.csv"
    pd.DataFrame(outputs).to_csv(out, index=False)
    print(f"Saved {out}; whole-pool extrapolation can be biased by selection and excludes downstream compute.")


if __name__ == "__main__":
    main()
