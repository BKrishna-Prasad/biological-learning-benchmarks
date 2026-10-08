import copy

import pytest
import torch

from biolearn.config import ExperimentConfig, ModelConfig
from biolearn.models import build_model
from biolearn.rules import Trainer, pc_errors, pc_infer, wrong_labels


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.manual_seed(9)


@pytest.mark.parametrize("rule", ["backprop", "forward_forward", "predictive_coding"])
@pytest.mark.parametrize("architecture", ["lenet", "mlp"])
def test_training_step_and_prediction(rule, architecture):
    cfg = ExperimentConfig(
        rule=rule, model=ModelConfig(architecture=architecture, hidden_dims=[12, 8])
    )
    cfg.training.pc_inference_steps = 3
    cfg.training.pc_inference_lr = 0.02
    model = build_model(cfg.model, rule)
    trainer = Trainer(model, cfg.training)
    before = [p.detach().clone() for p in model.parameters()]
    x, y = torch.rand(4, 1, 32, 32), torch.tensor([0, 3, 5, 9])
    metrics = trainer.step(x, y)
    assert torch.isfinite(torch.tensor(metrics["objective"]))
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    with torch.no_grad():
        prediction = model(x)
        features = model.representations(x)
    assert prediction.shape == (4, 10)
    assert all(v.shape[0] == 4 for v in features.values())


def test_wrong_labels_exclude_true_class():
    y = torch.arange(10).repeat(100)
    wrong = wrong_labels(y, 10)
    assert (wrong != y).all()
    assert wrong.min() >= 0 and wrong.max() < 10


def test_ff_local_loss_cannot_change_an_earlier_stage():
    model = build_model(ModelConfig(architecture="mlp", hidden_dims=[12, 8]), "forward_forward")
    x = torch.randn(3, 1, 32, 32)
    features = model.blocks[0](model.prepare(x, torch.tensor([1, 2, 3])))
    model.blocks[1](features.detach()).square().mean().backward()
    assert all(p.grad is None for p in model.blocks[0].parameters())
    assert any(p.grad is not None for p in model.blocks[1].parameters())


def test_pc_messages_equal_energy_gradient():
    model = build_model(ModelConfig(architecture="mlp", hidden_dims=[7, 5]), "predictive_coding")
    # Smooth linear stages avoid finite-difference ambiguity at ReLU boundaries.
    model.blocks = torch.nn.ModuleList(
        [torch.nn.Linear(1024, 7), torch.nn.Linear(7, 5), torch.nn.Linear(5, 10)]
    )
    x, y = torch.rand(2, 1, 32, 32), torch.tensor([2, 8])
    initial, target = pc_infer(model, x, y, 0, 0.01)
    states = [initial[0]] + [v.clone().requires_grad_() for v in initial[1:]]
    energy = sum(0.5 * e.square().sum() for e in pc_errors(model, states, target))
    gradients = torch.autograd.grad(energy, states[1:])
    stepped, _ = pc_infer(model, x, y, 1, 0.01)
    for old, new, gradient in zip(initial[1:], stepped[1:], gradients):
        torch.testing.assert_close((old - new) / 0.01, gradient, atol=2e-5, rtol=2e-4)
    new_energy = sum(0.5 * e.square().sum() for e in pc_errors(model, stepped, target))
    assert new_energy < energy


def test_bp_and_pc_start_with_identical_weights():
    cfg = ModelConfig()
    torch.manual_seed(42)
    bp = build_model(cfg, "backprop")
    torch.manual_seed(42)
    pc = build_model(cfg, "predictive_coding")
    for a, b in zip(bp.parameters(), pc.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_pc_weight_gradients_are_local_energy_derivatives():
    model = build_model(ModelConfig(architecture="mlp", hidden_dims=[7]), "predictive_coding")
    trainer = Trainer(model, ExperimentConfig().training)
    trainer.config.pc_inference_steps = 2
    trainer.config.pc_inference_lr = 0.02
    x, y = torch.rand(3, 1, 32, 32), torch.tensor([0, 5, 9])
    baseline = copy.deepcopy(model)
    states, target = pc_infer(baseline, x, y, 2, 0.02)
    objective = sum(
        0.5 * e.square().flatten(1).sum(1).mean() for e in pc_errors(baseline, states, target)
    )
    objective.backward()
    trainer.step(x, y)
    for actual, expected in zip(model.parameters(), baseline.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)
