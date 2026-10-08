"""Run explicit rule, random-seed, and training-sample budgets."""

import argparse
import copy

from .config import load_config
from .runner import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--rules",
        nargs="+",
        default=["backprop", "forward_forward", "predictive_coding"],
        choices=["backprop", "forward_forward", "predictive_coding"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--train-limits", nargs="+", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    base = load_config(args.config)
    limits = args.train_limits if args.train_limits is not None else [base.data.train_limit]
    configurations = []
    for limit in limits:
        for rule in args.rules:
            for seed in args.seeds:
                config = copy.deepcopy(base)
                config.rule, config.seed, config.data.train_limit = rule, seed, limit
                if args.output_dir:
                    config.output_dir = args.output_dir
                if args.download:
                    config.data.download = True
                configurations.append(config.validate())
    for config in configurations:
        print(run_experiment(config), flush=True)


if __name__ == "__main__":
    main()
