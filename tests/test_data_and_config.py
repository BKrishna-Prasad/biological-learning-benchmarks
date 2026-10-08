import pytest
import torch

from biolearn.config import DataConfig, from_dict, load_config
from biolearn.data import balanced_indices, load_data, targets, task_subset


def test_stratified_splits_disjoint_and_reproducible():
    cfg = DataConfig(name="synthetic", synthetic_train_size=200, synthetic_test_size=100)
    first, second = load_data(cfg), load_data(cfg)
    assert first.split_manifest == second.split_manifest
    assert not set(first.train.indices) & set(first.validation.indices)
    assert torch.unique(targets(first.train)).numel() == 10
    assert torch.unique(targets(first.validation)).numel() == 10
    assert set(targets(task_subset(first.train, [2, 3])).tolist()) == {2, 3}


def test_nested_balanced_budgets():
    y = torch.arange(10).repeat(20)
    small = balanced_indices(y, 30, 7)
    large = balanced_indices(y, 100, 7)
    assert small == large[:30]
    assert torch.equal(torch.bincount(y[small]), torch.full((10,), 3))


@pytest.mark.parametrize(
    "settings",
    [
        {"rule": "typo"},
        {"training": {"learning_raet": 0.1}},
        {"data": {"validation_fraction": 0}},
        {"training": {"batch_size": 0}},
        {"rule": "predictive_coding", "training": {"supervised_loss": "cross_entropy"}},
        {"sequential": {"enabled": True, "tasks": [[0, 1], [1, 2]]}},
        {"data": {"download": "false"}},
        {"training": {"pc_inference_lr": float("nan")}},
    ],
)
def test_invalid_configuration(settings):
    with pytest.raises(ValueError):
        from_dict(settings)


def test_all_example_configs_are_valid():
    from pathlib import Path

    configs = list((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))
    assert configs
    for path in configs:
        load_config(path)
