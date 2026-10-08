"""Explicit stage boundaries for matched networks and local learning rules."""

import torch
from torch import nn
from torch.nn import functional as F


def rms_normalize(x):
    """Normalize each sample over every feature/spatial dimension."""
    scale = x.square().flatten(1).mean(1).add(1e-8).sqrt()
    return x / scale.view(-1, *([1] * (x.ndim - 1)))


class StageNetwork(nn.Module):
    def __init__(self, config, rule, num_classes=10):
        super().__init__()
        self.rule = rule
        self.architecture = config.architecture
        self.num_classes = num_classes
        self.is_ff = rule == "forward_forward"
        if config.architecture == "lenet":
            pool = nn.AvgPool2d if config.pooling == "average" else nn.MaxPool2d
            channels = 1 + num_classes if self.is_ff else 1
            blocks = [
                nn.Sequential(nn.Conv2d(channels, 6, 5), nn.ReLU(), pool(2)),
                nn.Sequential(nn.Conv2d(6, 16, 5), nn.ReLU(), pool(2)),
                nn.Sequential(nn.Conv2d(16, 120, 5), nn.ReLU(), nn.Flatten()),
                nn.Sequential(nn.Linear(120, config.latent_dim), nn.ReLU()),
                nn.Sequential(nn.Linear(config.latent_dim, num_classes)),
            ]
            self.layer_names = ["conv1", "conv2", "conv3", "hidden", "output"]
        else:
            width = 32 * 32 + (num_classes if self.is_ff else 0)
            blocks = []
            for hidden in config.hidden_dims:
                blocks.append(nn.Sequential(nn.Linear(width, hidden), nn.ReLU()))
                width = hidden
            blocks.append(nn.Sequential(nn.Linear(width, num_classes)))
            self.layer_names = [f"hidden{i + 1}" for i in range(len(config.hidden_dims))]
            self.layer_names.append("output")
        if self.is_ff:
            blocks[-1].append(nn.ReLU())
        self.blocks = nn.ModuleList(blocks)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def prepare(self, x, labels=None):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 32, 32):
            raise ValueError("Expected images with shape (batch, 1, 32, 32)")
        if self.architecture == "mlp":
            x = x.flatten(1)
        if not self.is_ff:
            return x
        if labels is None:
            code = x.new_zeros(len(x), self.num_classes)
        else:
            code = F.one_hot(labels, self.num_classes).to(x.dtype)
        if self.architecture == "lenet":
            code = code[:, :, None, None].expand(-1, -1, 32, 32)
        return torch.cat((x, code), dim=1)

    def forward(self, x):
        """Return logits for supervised models or candidate goodness scores for FF."""
        if self.is_ff:
            return self.class_scores(x)
        state = self.prepare(x)
        for block in self.blocks:
            state = block(state)
        return state

    def goodness(self, x, labels):
        state = rms_normalize(self.prepare(x, labels))
        total = x.new_zeros(len(x))
        for block in self.blocks:
            raw = block(state)
            total = total + raw.square().flatten(1).mean(1)
            state = rms_normalize(raw)
        return total

    def class_scores(self, x):
        # Loop over candidates to bound memory rather than expanding the batch tenfold.
        return torch.stack(
            [
                self.goodness(x, torch.full((len(x),), c, device=x.device, dtype=torch.long))
                for c in range(self.num_classes)
            ],
            dim=1,
        )

    def representations(self, x, labels=None):
        state = self.prepare(x, labels)
        result = {"input": x.flatten(1)}
        if self.is_ff:
            state = rms_normalize(state)
        for name, block in zip(self.layer_names, self.blocks):
            state = block(state)
            result[name] = state.flatten(1)
            if self.is_ff:
                state = rms_normalize(state)
        return result


def build_model(config, rule):
    return StageNetwork(config, rule)
