"""Train one configuration and save a uniquely named run directory."""

import argparse

from .config import load_config
from .runner import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", help="Override the run root")
    parser.add_argument("--rule", choices=["backprop", "forward_forward", "predictive_coding"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--download", action="store_true", help="Allow public dataset download")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        for name in ("output_dir", "rule", "seed"):
            value = getattr(args, name)
            if value is not None:
                setattr(config, name, value)
        if args.download:
            config.data.download = True
        print(run_experiment(config))
    except (ValueError, RuntimeError, FloatingPointError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
