"""Backpropagation, layer-local goodness learning, and squared-error predictive coding."""

import math

import torch
from torch.nn import functional as F

from .models import rms_normalize


def supervised_loss(scores, labels, kind):
    if kind == "cross_entropy":
        return F.cross_entropy(scores, labels)
    target = F.one_hot(labels, scores.shape[1]).to(scores.dtype)
    # Half the squared Euclidean error, averaged over samples, not over classes.
    return 0.5 * (scores - target).square().sum(1).mean()


def wrong_labels(labels, classes):
    """Uniformly draw an incorrect label without rejection sampling."""
    return (labels + torch.randint(1, classes, labels.shape, device=labels.device)) % classes


def pc_errors(model, states, target):
    """Return v_l - f_l(v_{l-1}), with the final state clamped to the target."""
    predictions = [block(state) for block, state in zip(model.blocks, states)]
    desired = states[1:] + [target]
    return [value - prediction for value, prediction in zip(desired, predictions)]


def pc_infer(model, x, labels, steps, rate):
    """Relax hidden beliefs using simultaneous adjacent-stage messages.

    Minimize E = 1/2 sum_l ||v_l - f_l(v_{l-1})||^2 per sample.
    v_0 is the input and v_L is a fixed one-hot label. Weight values stay fixed
    during inference. Local Jacobian-vector products use PyTorch autograd.
    """
    with torch.no_grad():
        states = [model.prepare(x).detach()]
        for block in model.blocks[:-1]:
            states.append(block(states[-1]).detach())
        target = F.one_hot(labels, model.num_classes).to(x.dtype)
    for _ in range(steps):
        beliefs = [states[0]] + [v.detach().requires_grad_(True) for v in states[1:]]
        predictions = [block(v) for block, v in zip(model.blocks, beliefs)]
        desired = beliefs[1:] + [target]
        errors = [(v - p).detach() for v, p in zip(desired, predictions)]
        updated = [states[0]]
        for layer in range(1, len(states)):
            feedback = torch.autograd.grad(
                predictions[layer],
                beliefs[layer],
                grad_outputs=errors[layer],
                retain_graph=False,
                create_graph=False,
            )[0]
            updated.append((beliefs[layer] + rate * (feedback - errors[layer - 1])).detach())
        states = updated
        if any(not torch.isfinite(v).all() for v in states):
            raise FloatingPointError("PC inference diverged; reduce pc_inference_lr")
    return states, target


class Trainer:
    """Share experiment bookkeeping while retaining rule-specific update procedures."""

    def __init__(self, model, config):
        self.model, self.config = model, config
        self.optimizers = []
        self.reset_optimizer()

    def reset_optimizer(self):
        optimizer = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[self.config.optimizer]
        groups = (
            [block.parameters() for block in self.model.blocks]
            if self.model.is_ff
            else [self.model.parameters()]
        )
        self.optimizers = [optimizer(params, lr=self.config.learning_rate) for params in groups]

    def step(self, x, labels):
        self.model.train()
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        if self.model.rule == "backprop":
            loss = supervised_loss(self.model(x), labels, self.config.supervised_loss)
            loss.backward()
            local_losses = [loss.detach()]
        elif self.model.is_ff:
            positive = rms_normalize(self.model.prepare(x, labels))
            negative = rms_normalize(
                self.model.prepare(x, wrong_labels(labels, self.model.num_classes))
            )
            local_losses = []
            for block in self.model.blocks:
                pos, neg = block(positive.detach()), block(negative.detach())
                gpos = pos.square().flatten(1).mean(1)
                gneg = neg.square().flatten(1).mean(1)
                local = 0.5 * (
                    F.softplus(self.config.ff_threshold - gpos).mean()
                    + F.softplus(gneg - self.config.ff_threshold).mean()
                )
                local.backward()
                local_losses.append(local.detach())
                positive, negative = rms_normalize(pos.detach()), rms_normalize(neg.detach())
            loss = torch.stack(local_losses).mean()
        else:
            states, target = pc_infer(
                self.model, x, labels, self.config.pc_inference_steps, self.config.pc_inference_lr
            )
            local_losses = []
            for error in pc_errors(self.model, states, target):
                local = 0.5 * error.square().flatten(1).sum(1).mean()
                local.backward()
                local_losses.append(local.detach())
            loss = torch.stack(local_losses).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training objective; check learning/inference rates")
        for p in self.model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError("Nonfinite parameter gradient; run aborted")
        for optimizer in self.optimizers:
            optimizer.step()
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite objective")
        return {"objective": value, "local_objectives": [float(v) for v in local_losses]}
