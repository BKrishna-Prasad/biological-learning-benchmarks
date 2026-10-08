"""Deterministic class-balanced subsets of ten-class, grayscale images."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset


@dataclass
class DataBundle:
    train: Subset
    validation: Subset
    test: Subset
    split_manifest: dict
    num_classes: int = 10


def targets(dataset):
    if isinstance(dataset, Subset):
        return targets(dataset.dataset)[dataset.indices]
    if isinstance(dataset, TensorDataset):
        return dataset.tensors[1]
    return torch.as_tensor(dataset.targets, dtype=torch.long)


def balanced_indices(labels, limit, seed):
    """Round-robin class samples; smaller budgets are prefixes of larger budgets."""
    generator = torch.Generator().manual_seed(seed)
    pools = []
    for label in range(10):
        index = torch.where(labels == label)[0]
        pools.append(index[torch.randperm(len(index), generator=generator)].tolist())
    ordered = [pool[i] for i in range(max(map(len, pools))) for pool in pools if i < len(pool)]
    if limit is not None and limit > len(ordered):
        raise ValueError(f"Requested {limit} examples, but only {len(ordered)} are available")
    return ordered if limit is None else ordered[:limit]


def _synthetic(size, seed):
    if size < 10:
        raise ValueError("Synthetic datasets need at least ten examples")
    generator = torch.Generator().manual_seed(seed)
    y = torch.arange(size) % 10
    # Shared spatial templates across splits, with independent observation noise.
    templates = torch.zeros(10, 1, 32, 32)
    for label in range(10):
        row, col = 3 + (label // 5) * 16, 2 + (label % 5) * 6
        templates[label, :, row : row + 8, col : col + 4] = 1.0
    x = templates[y] + 0.08 * torch.randn(size, 1, 32, 32, generator=generator)
    return TensorDataset(x, y)


def load_data(config):
    """Keep the official test partition outside both training and validation."""
    if config.name == "synthetic":
        source = _synthetic(config.synthetic_train_size, config.split_seed + 1)
        test = _synthetic(config.synthetic_test_size, config.split_seed + 2)
        preprocessing = {"image_size": 32, "normalization": "none", "noise_std": 0.08}
    else:
        from torchvision import datasets, transforms

        cls = {"mnist": datasets.MNIST, "fashion_mnist": datasets.FashionMNIST}[config.name]
        transform = transforms.Compose(
            [
                transforms.Resize((32, 32), antialias=True),
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )
        source = cls(config.root, train=True, download=config.download, transform=transform)
        test = cls(config.root, train=False, download=config.download, transform=transform)
        preprocessing = {
            "image_size": 32,
            "mean": 0.1307,
            "std": 0.3081,
            "resize": "PIL bilinear with antialias",
        }
    labels = targets(source)
    generator = torch.Generator().manual_seed(config.split_seed)
    train_index, val_index = [], []
    for label in range(10):
        index = torch.where(labels == label)[0]
        if len(index) < 2:
            raise ValueError(f"Class {label} requires at least two source examples")
        index = index[torch.randperm(len(index), generator=generator)]
        count = max(1, min(len(index) - 1, round(len(index) * config.validation_fraction)))
        val_index.extend(index[:count].tolist())
        train_index.extend(index[count:].tolist())
    train_index = [
        train_index[i]
        for i in balanced_indices(labels[train_index], config.train_limit, config.split_seed + 10)
    ]
    val_index = [
        val_index[i]
        for i in balanced_indices(
            labels[val_index], config.validation_limit, config.split_seed + 11
        )
    ]
    test_index = balanced_indices(targets(test), config.test_limit, config.split_seed + 12)
    manifest = {
        "train_indices": train_index,
        "validation_indices": val_index,
        "test_indices": test_index,
        "preprocessing": preprocessing,
    }
    digest = hashlib.sha256()
    for index in (train_index, val_index, test_index):
        digest.update(np.asarray(index, dtype=np.int64).tobytes())
    manifest["index_sha256"] = digest.hexdigest()
    return DataBundle(
        Subset(source, train_index), Subset(source, val_index), Subset(test, test_index), manifest
    )


def make_loader(dataset, batch_size, shuffle=False, seed=0):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
        drop_last=False,
    )


def task_subset(dataset, classes):
    index = torch.where(torch.isin(targets(dataset), torch.tensor(classes)))[0].tolist()
    if not index:
        raise ValueError(f"No examples for task classes {classes}")
    return Subset(dataset, index)
