import json

import numpy as np
import pytest
import torch

from biolearn.artifacts import load_checkpoint
from biolearn.compare import compare
from biolearn.config import from_dict
from biolearn.data import load_data, make_loader
from biolearn.evaluation import evaluate, forgetting
from biolearn.representations import analyze, rdm, rdm_similarity
from biolearn.runner import run_experiment


def small_config(tmp_path, rule, sequential=False):
    return from_dict(
        {
            "rule": rule,
            "num_threads": 1,
            "output_dir": str(tmp_path / "runs"),
            "data": {
                "name": "synthetic",
                "synthetic_train_size": 100,
                "synthetic_test_size": 50,
                "validation_fraction": 0.2,
            },
            "model": {"architecture": "mlp", "hidden_dims": [8]},
            "training": {
                "epochs": 1,
                "batch_size": 25,
                "pc_inference_steps": 2,
                "pc_inference_lr": 0.02,
            },
            "representations": {"samples_per_class": 2},
            "sequential": {"enabled": sequential, "tasks": [[0, 1], [2, 3]], "epochs_per_task": 1},
        }
    )


@pytest.mark.parametrize("rule", ["backprop", "forward_forward", "predictive_coding"])
@pytest.mark.parametrize("sequential", [False, True])
def test_end_to_end_checkpoint_and_schema(tmp_path, rule, sequential):
    cfg = small_config(tmp_path, rule, sequential)
    path = run_experiment(cfg, progress=False)
    record = json.loads((path / "run.json").read_text())
    assert record["status"] == "complete"
    model, restored = load_checkpoint(path / "checkpoint.pt")
    data = load_data(restored.data)
    metrics = evaluate(model, make_loader(data.test, 25), torch.device("cpu"))
    assert metrics == record["test"]
    arrays = dict(np.load(path / "representations.npz", allow_pickle=False))
    assert arrays["hidden1"].shape == (20, 8)
    assert arrays["sample_ids"].shape == (20,)
    assert (
        record["test"]["loss"] is None if rule == "forward_forward" else record["test"]["loss"] >= 0
    )
    if sequential:
        assert np.array(record["sequential"]["accuracy_matrix"]).shape == (2, 2)


def test_forgetting_direction_and_units():
    result = forgetting([[0.9, 0.1], [0.4, 0.8]])
    assert result["mean_post_training_drop"] == pytest.approx(0.5)
    assert result["backward_transfer"] == pytest.approx(-0.5)
    assert result["final_average_accuracy"] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        forgetting([[90, 10], [40, 80]])


def test_rdms_and_undefined_correlations():
    x = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    matrix = rdm(x)
    np.testing.assert_allclose(matrix, 1.5 * (1 - np.eye(3)), atol=1e-14)
    np.testing.assert_allclose(rdm(x, "squared_euclidean"), (2 / 3) * (1 - np.eye(3)))
    dead = rdm(np.zeros((3, 4)))
    assert np.isnan(dead[0, 1])
    assert rdm_similarity(dead, matrix) is None


def test_reports_and_alignment_checks(tmp_path):
    paths = [
        run_experiment(small_config(tmp_path, rule), progress=False)
        for rule in ("backprop", "forward_forward", "predictive_coding")
    ]
    report = compare(paths, tmp_path / "report")
    assert (report / "comparison.csv").is_file()
    assert (report / "comparison.png").stat().st_size > 1000
    analyze(paths, tmp_path / "analysis", layer="hidden1")
    assert (tmp_path / "analysis" / "representations.json").is_file()
    arrays = dict(np.load(paths[-1] / "representations.npz", allow_pickle=False))
    arrays["sample_ids"] = arrays["sample_ids"][::-1]
    np.savez_compressed(paths[-1] / "representations.npz", **arrays)
    with pytest.raises(ValueError, match="identical examples"):
        analyze(paths, tmp_path / "bad_analysis", layer="hidden1")
