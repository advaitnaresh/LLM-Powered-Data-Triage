"""Command line entry point.

    triage stats  configs/r8_earn.yaml      # cleaned dataset + class counts
    triage run    configs/r8_earn.yaml      # run all methods x budgets x seeds
    triage report outputs/r8_earn           # summary table + plots
"""

from __future__ import annotations

import argparse

import pandas as pd

from .config import load_config
from .data import class_counts, load_dataset
from .pipeline import prepare, run_experiment
from .report import report
from .export import export_trajectory


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="triage")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("stats", "run"):
        p = sub.add_parser(name)
        p.add_argument("config")
    p = sub.add_parser("report")
    p.add_argument("run_dir")
    p = sub.add_parser("export")
    p.add_argument("run_dir")
    p.add_argument("--method", required=True)
    p.add_argument("--seed", required=True, type=int)
    args = parser.parse_args(argv)

    pd.set_option("display.width", 200)
    if args.cmd == "stats":
        cfg = load_config(args.config)
        df = load_dataset(cfg.dataset)
        print(f"{cfg.dataset.name}: {len(df)} records after cleaning\n")
        print(class_counts(df).to_string())
        s = prepare(cfg)
        print(f"\nTask '{cfg.dataset.positive_label}' vs rest: "
              f"pool={len(s.pool)} (pos {s.pool['gold'].mean():.3%}), val={len(s.val)}, test={len(s.test)}")
    elif args.cmd == "run":
        cfg = load_config(args.config)
        run_experiment(cfg)
        print(report(f"{cfg.output_dir}/{cfg.name}").to_string(index=False))
    elif args.cmd == "report":
        print(report(args.run_dir).to_string(index=False))
    elif args.cmd == "export":
        print(f"Saved classifier and remaining-pool predictions to {export_trajectory(args.run_dir, args.method, args.seed)}")


if __name__ == "__main__":
    main()
