"""Validated, serializable experiment settings."""

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    name: str = "mnist"
    root: str = "data"
    download: bool = False
    validation_fraction: float = 0.1
    split_seed: int = 123
    train_limit: int | None = None
    validation_limit: int | None = None
    test_limit: int | None = None
    synthetic_train_size: int = 400
    synthetic_test_size: int = 200


@dataclass
class ModelConfig:
    architecture: str = "lenet"
    latent_dim: int = 84
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64])
    pooling: str = "average"


@dataclass
class TrainingConfig:
    epochs: int = 25
    batch_size: int = 32
    learning_rate: float = 0.001
    optimizer: str = "adam"
    supervised_loss: str = "mse"
    ff_threshold: float = 2.0
    pc_inference_steps: int = 20
    pc_inference_lr: float = 0.1


@dataclass
class RepresentationConfig:
    samples_per_class: int = 20
    ff_conditioning: str = "neutral"


@dataclass
class SequentialConfig:
    enabled: bool = False
    tasks: list[list[int]] = field(default_factory=lambda: [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]])
    epochs_per_task: int = 10
    reset_optimizer: bool = False


@dataclass
class ExperimentConfig:
    rule: str = "backprop"
    seed: int = 42
    device: str = "cpu"
    deterministic: bool = True
    num_threads: int = 2
    output_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    representations: RepresentationConfig = field(default_factory=RepresentationConfig)
    sequential: SequentialConfig = field(default_factory=SequentialConfig)

    def validate(self):
        """Reject unsupported combinations before loading data or creating outputs."""
        choices = [
            (self.rule, {"backprop", "forward_forward", "predictive_coding"}, "rule"),
            (self.data.name, {"mnist", "fashion_mnist", "synthetic"}, "data.name"),
            (self.model.architecture, {"lenet", "mlp"}, "model.architecture"),
            (self.model.pooling, {"average", "max"}, "model.pooling"),
            (self.training.optimizer, {"adam", "sgd"}, "training.optimizer"),
            (self.training.supervised_loss, {"mse", "cross_entropy"}, "supervised_loss"),
            (
                self.representations.ff_conditioning,
                {"neutral", "predicted", "true_label"},
                "ff_conditioning",
            ),
            (self.device, {"cpu", "cuda", "auto"}, "device"),
        ]
        for value, allowed, name in choices:
            if value not in allowed:
                raise ValueError(f"{name} must be one of {sorted(allowed)}; got {value!r}")
        if self.rule == "predictive_coding" and self.training.supervised_loss != "mse":
            raise ValueError("Predictive coding uses squared error to one-hot targets (mse).")
        if not 0 < self.data.validation_fraction < 1:
            raise ValueError("validation_fraction must lie strictly between 0 and 1")
        integers = {
            "seed": self.seed,
            "split_seed": self.data.split_seed,
            "epochs": self.training.epochs,
            "batch_size": self.training.batch_size,
            "num_threads": self.num_threads,
            "latent_dim": self.model.latent_dim,
            "pc_inference_steps": self.training.pc_inference_steps,
            "epochs_per_task": self.sequential.epochs_per_task,
            "synthetic_train_size": self.data.synthetic_train_size,
            "synthetic_test_size": self.data.synthetic_test_size,
        }
        integers.update({f"hidden_dims[{i}]": d for i, d in enumerate(self.model.hidden_dims)})
        for name, value in integers.items():
            minimum = 0 if name in {"seed", "split_seed"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not self.model.hidden_dims:
            raise ValueError("hidden_dims must contain at least one hidden layer")
        for name in ("train_limit", "validation_limit", "test_limit"):
            value = getattr(self.data, name)
            if value is not None and (type(value) is not int or value < 10):
                raise ValueError(f"{name} must be null or an integer >= 10")
        for name in ("learning_rate", "pc_inference_lr", "ff_threshold"):
            value = getattr(self.training, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        n = self.representations.samples_per_class
        if type(n) is not int or n < 0:
            raise ValueError("samples_per_class must be an integer >= 0 (0 disables extraction)")
        for name in ("download",):
            if type(getattr(self.data, name)) is not bool:
                raise ValueError(f"data.{name} must be a boolean")
        for value in (self.deterministic, self.sequential.enabled, self.sequential.reset_optimizer):
            if type(value) is not bool:
                raise ValueError("deterministic and sequential flags must be booleans")
        if self.sequential.enabled:
            tasks = self.sequential.tasks
            flat = [x for task in tasks for x in task]
            if len(tasks) < 2 or any(not task for task in tasks):
                raise ValueError("Sequential learning requires at least two nonempty tasks")
            if any(type(x) is not int or x not in range(10) for x in flat):
                raise ValueError("Task labels must be integers in 0..9")
            if len(set(flat)) != len(flat):
                raise ValueError("Task class groups must be disjoint")
        return self

    def to_dict(self):
        return asdict(self)


def _construct(cls, value):
    if not isinstance(value, dict):
        raise ValueError(f"{cls.__name__} settings must be a mapping")
    unknown = set(value) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} settings: {sorted(unknown)}")
    return cls(**value)


def from_dict(value):
    """Build a configuration with defaults and reject misspelled keys."""
    if not isinstance(value, dict):
        raise ValueError("Configuration must be a mapping")
    value = dict(value)
    nested = {
        "data": DataConfig,
        "model": ModelConfig,
        "training": TrainingConfig,
        "representations": RepresentationConfig,
        "sequential": SequentialConfig,
    }
    for name, cls in nested.items():
        if name in value:
            value[name] = _construct(cls, value[name])
    return _construct(ExperimentConfig, value).validate()


def load_config(path):
    """Read YAML; paths in configuration resolve relative to the working directory."""
    return from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
