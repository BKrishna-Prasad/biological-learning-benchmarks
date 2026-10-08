"""Compare completed runs without mixing datasets, splits, or experimental protocols."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .artifacts import write_json


def collect(paths):
    found = []
    for value in paths:
        path = Path(value)
        if (path / "run.json").is_file():
            found.append(path / "run.json")
        elif path.is_file() and path.name == "run.json":
            found.append(path)
        elif path.is_dir():
            found.extend(sorted(path.glob("*/run.json")))
        else:
            raise ValueError(f"No run directory at {path}")
    records = []
    for path in sorted(set(found)):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema_version") != 1 or record.get("status") != "complete":
            raise ValueError(f"{path}: only completed schema-1 runs can be compared")
        splits = json.loads((path.parent / "splits.json").read_text(encoding="utf-8"))
        records.append((path.parent, record, splits))
    if not records:
        raise ValueError("No runs found")
    return records


def validate_comparison(runs):
    first = runs[0][1]
    reference_splits = runs[0][2]
    cfg = first["config"]
    training_by_rule = {}
    for _, record, splits in runs:
        current = record["config"]
        rule = current["rule"]
        if rule in training_by_rule and current["training"] != training_by_rule[rule]:
            raise ValueError(f"Cannot aggregate differing training settings for {rule}")
        training_by_rule[rule] = current["training"]
        for key in ("model", "sequential", "deterministic"):
            if current[key] != cfg[key]:
                raise ValueError(f"Cannot compare differing {key} settings")
        for key in (
            "name",
            "split_seed",
            "validation_fraction",
            "synthetic_train_size",
            "synthetic_test_size",
        ):
            if current["data"][key] != cfg["data"][key]:
                raise ValueError(f"Cannot compare differing data.{key}")
        for key in ("validation_indices", "test_indices", "preprocessing"):
            if splits[key] != reference_splits[key]:
                raise ValueError(f"Cannot compare differing {key}")
        for key in ("epochs", "batch_size", "optimizer", "learning_rate", "supervised_loss"):
            if current["training"][key] != cfg["training"][key]:
                raise ValueError(f"Cannot compare differing training.{key}")
        for key in ("device", "device_name", "platform", "processor", "torch_threads", "packages"):
            if record["environment"][key] != first["environment"][key]:
                raise ValueError(f"Timing requires a common environment; differing {key}")
    keys = [
        (r[1]["config"]["rule"], r[1]["config"]["seed"], r[1]["data_sizes"]["train"]) for r in runs
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated rule/seed/budget runs cannot be treated as independent seeds")


def compare(paths, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = collect(paths)
    validate_comparison(runs)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    rows, groups = [], {}
    for path, record, _ in runs:
        row = {
            "run": path.name,
            "rule": record["config"]["rule"],
            "seed": record["config"]["seed"],
            "dataset": record["config"]["data"]["name"],
            "architecture": record["config"]["model"]["architecture"],
            "n_train": record["data_sizes"]["train"],
            "examples_seen": record["examples_seen"],
            "test_accuracy": record["test"]["accuracy"],
            "test_macro_f1": record["test"]["macro_f1"],
            "train_seconds": record["total_train_seconds"],
            "test_seconds": record["test_seconds"],
            "parameters": record["parameter_count"],
            "mean_post_training_drop": record["sequential"]["metrics"]["mean_post_training_drop"]
            if record["sequential"]
            else None,
        }
        rows.append(row)
        groups.setdefault((row["rule"], row["n_train"]), []).append(row)
    with (destination / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate = []
    for (rule, budget), members in sorted(groups.items()):
        accuracies = [r["test_accuracy"] for r in members]
        aggregate.append(
            {
                "rule": rule,
                "n_train": budget,
                "n_seeds": len(members),
                "accuracy_mean": float(np.mean(accuracies)),
                "accuracy_std": float(np.std(accuracies, ddof=1)) if len(members) > 1 else None,
                "training_seconds_mean": float(np.mean([r["train_seconds"] for r in members])),
            }
        )
    write_json(
        destination / "comparison.json",
        {
            "runs": rows,
            "aggregate": aggregate,
            "accuracy_unit": "fraction",
            "timing": "same recorded environment; training excludes evaluation",
            "interpretation": (
                "Small budgets and single seeds do not support broad algorithm rankings."
            ),
        },
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    names_by_rule = {"backprop": "BP", "forward_forward": "FF", "predictive_coding": "PC"}
    colors = {"backprop": "#4477aa", "forward_forward": "#ee7733", "predictive_coding": "#228833"}
    seeds = sorted({r[1]["config"]["seed"] for r in runs})
    line_styles = {seed: ["-", "--", ":", "-."][i % 4] for i, seed in enumerate(seeds)}
    for _, record, _ in runs:
        rule = record["config"]["rule"]
        style = {"color": colors[rule], "linestyle": line_styles[record["config"]["seed"]]}
        label = (
            f"{names_by_rule[rule]} / n={record['data_sizes']['train']}"
            f" / seed {record['config']['seed']}"
        )
        history = record["history"]
        acc = [h["validation"]["accuracy"] * 100 for h in history]
        axes[0].plot([h["examples_seen"] for h in history], acc, marker=".", label=label, **style)
        axes[1].plot(
            np.cumsum([h["train_seconds"] for h in history]), acc, marker=".", label=label, **style
        )
    axes[0].set_xlabel("Training example presentations")
    axes[0].set_title("Learning versus exposure")
    axes[1].set_xlabel("Training seconds (evaluation excluded)")
    axes[1].set_title("Learning versus measured time")
    for ax in axes[:2]:
        ax.set_ylabel("Validation accuracy (%)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.2)
    names = [f"{names_by_rule[r['rule']]}\nn={r['n_train']}" for r in aggregate]
    means = [r["accuracy_mean"] * 100 for r in aggregate]
    errors = [(r["accuracy_std"] or 0) * 100 for r in aggregate]
    axes[2].bar(
        range(len(names)),
        means,
        yerr=errors,
        capsize=3,
        color=[colors[r["rule"]] for r in aggregate],
    )
    axes[2].set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
    axes[2].set_ylabel("Test accuracy (%)")
    axes[2].set_title("Test accuracy (mean ± SD)")
    axes[2].set_ylim(0, 100)
    axes[0].legend(fontsize=6)
    title = runs[0][1]["config"]["data"]["name"].upper()
    fig.suptitle(
        f"{title}: {runs[0][1]['config']['model']['architecture']} learning-rule comparison"
    )
    fig.savefig(destination / "comparison.png", dpi=160)
    plt.close(fig)
    if runs[0][1]["sequential"]:
        fig, axes = plt.subplots(
            1, len(runs), figsize=(4 * len(runs), 4), squeeze=False, constrained_layout=True
        )
        for i, (_, record, _) in enumerate(runs):
            matrix = np.array(record["sequential"]["accuracy_matrix"])
            image = axes[0, i].imshow(matrix * 100, cmap="viridis", vmin=0, vmax=100)
            axes[0, i].set_title(record["config"]["rule"])
            axes[0, i].set_xlabel("Evaluated task")
            axes[0, i].set_ylabel("After training task")
            ticks = range(len(matrix))
            axes[0, i].set_xticks(ticks, range(1, len(matrix) + 1))
            axes[0, i].set_yticks(ticks, range(1, len(matrix) + 1))
            fig.colorbar(image, ax=axes[0, i], label="Accuracy (%)")
        fig.savefig(destination / "sequential.png", dpi=160)
        plt.close(fig)
    else:
        (destination / "sequential.png").unlink(missing_ok=True)
    lines = [
        "# Executed comparison",
        "",
        "All numbers below come from completed run records.",
        "",
        "| Rule | Training examples | Seeds | Test accuracy | Training time |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate:
        uncertainty = (
            f" ± {row['accuracy_std'] * 100:.2f}" if row["accuracy_std"] is not None else ""
        )
        lines.append(
            f"| {row['rule']} | {row['n_train']} | {row['n_seeds']} | "
            f"{row['accuracy_mean'] * 100:.2f}{uncertainty}% | "
            f"{row['training_seconds_mean']:.2f} s |"
        )
    lines.extend(
        [
            "",
            "Error bars show sample standard deviation across seeds when available.",
            "Training time excludes validation, test prediction, and representation extraction.",
            "Example presentations measure repeated data exposure, not unique sample efficiency.",
            "Compare explicit unique-data budgets to study sample efficiency.",
            "",
            "![Comparison](comparison.png)",
            "",
        ]
    )
    (destination / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", nargs="+", help="Run directories or roots containing run directories"
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        print(compare(args.runs, args.output))
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
