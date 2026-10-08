"""Portable run records and trusted-local checkpoint loading."""

import json
import platform
import random
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch

from .config import from_dict
from .models import build_model


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def seed_everything(seed, deterministic, num_threads):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(num_threads)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(name)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def environment(device):
    packages = {}
    for name in ("torch", "torchvision", "numpy", "scikit-learn", "matplotlib", "PyYAML"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    try:
        revision = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False
            ).stdout.strip()
            or None
        )
    except (OSError, subprocess.TimeoutExpired):
        revision = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_threads": torch.get_num_threads(),
        "packages": packages,
        "cuda_version": torch.version.cuda,
        "git_commit": revision,
    }


def save_checkpoint(path, model, trainer, config):
    torch.save(
        {
            "schema_version": 1,
            "config": config.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_states": [o.state_dict() for o in trainer.optimizers],
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    """Load a checkpoint produced by this package using restricted tensor deserialization."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint schema")
    config = from_dict(saved["config"])
    model = build_model(config.model, config.rule).to(device)
    model.load_state_dict(saved["model_state"], strict=True)
    model.eval()
    return model, config
