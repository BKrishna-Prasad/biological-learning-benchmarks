"""Execute standard or sequential experiments and save auditable run artifacts."""

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .artifacts import (
    environment,
    save_checkpoint,
    seed_everything,
    select_device,
    synchronize,
    write_json,
)
from .data import load_data, make_loader, targets, task_subset
from .evaluation import evaluate, forgetting
from .models import build_model
from .representations import extract
from .rules import Trainer


def timed_evaluate(model, loader, device, loss_kind):
    synchronize(device)
    start = time.perf_counter()
    metrics = evaluate(model, loader, device, loss_kind)
    synchronize(device)
    return metrics, time.perf_counter() - start


def train_epoch(trainer, loader, device):
    synchronize(device)
    start = time.perf_counter()
    total, samples, batches = 0.0, 0, 0
    locals_sum = None
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        metrics = trainer.step(x, y)
        total += metrics["objective"] * len(y)
        values = np.asarray(metrics["local_objectives"]) * len(y)
        locals_sum = values if locals_sum is None else locals_sum + values
        samples += len(y)
        batches += 1
    synchronize(device)
    if samples == 0:
        raise ValueError("Cannot train on an empty dataset")
    return {
        "training_objective": total / samples,
        "local_training_objectives": (locals_sum / samples).tolist(),
        "train_seconds": time.perf_counter() - start,
        "examples_in_epoch": samples,
        "batches": batches,
    }


def run_experiment(config, progress=True):
    config.validate()
    seed_everything(config.seed, config.deterministic, config.num_threads)
    device = select_device(config.device)
    load_start = time.perf_counter()
    data = load_data(config.data)
    if config.representations.samples_per_class:
        smallest = min(int((targets(data.test) == c).sum()) for c in range(10))
        if config.representations.samples_per_class > smallest:
            raise ValueError(f"Representation budget exceeds test class availability ({smallest})")
    load_seconds = time.perf_counter() - load_start
    model = build_model(config.model, config.rule).to(device)
    trainer = Trainer(model, config.training)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    mode = "sequential" if config.sequential.enabled else "standard"
    run_id = (
        f"{config.data.name}-{config.rule}-{mode}-s{config.seed}-{timestamp}-{uuid.uuid4().hex[:8]}"
    )
    destination = Path(config.output_dir) / run_id
    destination.mkdir(parents=True, exist_ok=False)
    config_dict = config.to_dict()
    (destination / "config.yaml").write_text(
        yaml.safe_dump(config_dict, sort_keys=False), encoding="utf-8"
    )
    write_json(destination / "splits.json", data.split_manifest)
    objective = {
        "backprop": config.training.supervised_loss,
        "forward_forward": "mean_layer_softplus_goodness",
        "predictive_coding": "sum_layer_squared_prediction_error",
    }[config.rule]
    record = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "running",
        "config": config_dict,
        "environment": environment(device),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "data_sizes": {
            "train": len(data.train),
            "validation": len(data.validation),
            "test": len(data.test),
        },
        "split_index_sha256": data.split_manifest["index_sha256"],
        "objective_kind": objective,
        "history": [],
        "representations": None,
        "sequential": None,
        "data_load_seconds": load_seconds,
    }
    write_json(destination / "run.json", record)
    try:
        val_loader = make_loader(data.validation, config.training.batch_size)
        test_loader = make_loader(data.test, config.training.batch_size)
        initial, initial_seconds = timed_evaluate(
            model, val_loader, device, config.training.supervised_loss
        )
        record["initial_validation"] = initial
        record["initial_validation_seconds"] = initial_seconds
        epochs = config.training.epochs
        phases = [list(range(10))]
        if config.sequential.enabled:
            phases = config.sequential.tasks
            epochs = config.sequential.epochs_per_task
        task_tests = (
            [
                make_loader(task_subset(data.test, task), config.training.batch_size)
                for task in phases
            ]
            if config.sequential.enabled
            else []
        )
        matrix, seen, batches_seen = [], 0, 0
        for stage, classes in enumerate(phases):
            training_set = (
                task_subset(data.train, classes) if config.sequential.enabled else data.train
            )
            loader = make_loader(
                training_set, config.training.batch_size, True, config.seed + stage
            )
            if stage and config.sequential.reset_optimizer:
                trainer.reset_optimizer()
            for epoch in range(epochs):
                row = train_epoch(trainer, loader, device)
                seen += row["examples_in_epoch"]
                batches_seen += row["batches"]
                validation, seconds = timed_evaluate(
                    model, val_loader, device, config.training.supervised_loss
                )
                row.update(
                    {
                        "epoch": len(record["history"]) + 1,
                        "stage": stage + 1,
                        "epoch_in_stage": epoch + 1,
                        "examples_seen": seen,
                        "validation": validation,
                        "validation_seconds": seconds,
                    }
                )
                if config.sequential.enabled:
                    task_results = [
                        timed_evaluate(model, t, device, config.training.supervised_loss)
                        for t in task_tests
                    ]
                    row["task_accuracy"] = [m["accuracy"] for m, _ in task_results]
                    row["task_evaluation_seconds"] = sum(s for _, s in task_results)
                record["history"].append(row)
                if progress:
                    print(
                        f"{config.rule}: stage {stage + 1}, epoch {epoch + 1}/{epochs}, "
                        f"validation accuracy={validation['accuracy']:.3f}, "
                        f"training={row['train_seconds']:.2f}s",
                        flush=True,
                    )
                write_json(destination / "run.json", record)
            if config.sequential.enabled:
                matrix.append(row["task_accuracy"])
        if matrix:
            record["sequential"] = {
                "tasks": phases,
                "accuracy_matrix": matrix,
                "metrics": forgetting(matrix),
                "prediction_space": "all ten classes; no task identity at inference",
            }
        final, final_seconds = timed_evaluate(
            model, test_loader, device, config.training.supervised_loss
        )
        record["test"] = final
        record["test_seconds"] = final_seconds
        record["total_train_seconds"] = sum(h["train_seconds"] for h in record["history"])
        record["examples_seen"] = seen
        record["work"] = {
            "training_batches": batches_seen,
            "optimizer_steps": batches_seen * len(trainer.optimizers),
            "pc_inference_iterations": batches_seen * config.training.pc_inference_steps
            if config.rule == "predictive_coding"
            else 0,
            "ff_positive_negative_views": 2 * seen if model.is_ff else 0,
        }
        save_checkpoint(destination / "checkpoint.pt", model, trainer, config)
        record["checkpoint"] = "checkpoint.pt"
        if config.representations.samples_per_class:
            start = time.perf_counter()
            features = extract(
                model,
                data.test,
                config.representations.samples_per_class,
                device,
                config.representations.ff_conditioning,
            )
            np.savez_compressed(destination / "representations.npz", **features)
            record["representation_seconds"] = time.perf_counter() - start
            record["representations"] = {
                "path": "representations.npz",
                "layers": ["input", *model.layer_names],
                "n_samples": len(features["labels"]),
                "conditioning": config.representations.ff_conditioning
                if model.is_ff
                else "image_only",
                "representation_type": "feedforward stage activations before FF normalization",
            }
        record["status"] = "complete"
        write_json(destination / "run.json", record)
    except Exception as error:
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        write_json(destination / "run.json", record)
        raise
    return destination
