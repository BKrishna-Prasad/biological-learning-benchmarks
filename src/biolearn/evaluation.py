"""Prediction metrics and task-retention summaries."""

import numpy as np
import torch

from .rules import supervised_loss


@torch.no_grad()
def evaluate(model, loader, device, loss_kind="mse"):
    model.eval()
    confusion = torch.zeros(model.num_classes, model.num_classes, dtype=torch.long)
    total_loss, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        scores = model(x)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite evaluation scores")
        predictions = scores.argmax(1)
        pairs = (y * model.num_classes + predictions).cpu()
        confusion += torch.bincount(pairs, minlength=model.num_classes**2).reshape_as(confusion)
        if not model.is_ff:
            total_loss += float(supervised_loss(scores, y, loss_kind)) * len(y)
        count += len(y)
    if count == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    true_count = confusion.sum(1).double()
    pred_count = confusion.sum(0).double()
    diagonal = confusion.diag().double()
    precision = diagonal / pred_count.clamp_min(1)
    recall = diagonal / true_count.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    present = true_count > 0
    return {
        "accuracy": float(diagonal.sum() / count),
        "macro_precision": float(precision[present].mean()),
        "macro_recall": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "loss": None if model.is_ff else total_loss / count,
        "loss_kind": None if model.is_ff else loss_kind,
        "n_samples": count,
        "confusion_matrix": confusion.tolist(),
        "per_class_accuracy": [
            float(recall[c]) if present[c] else None for c in range(model.num_classes)
        ],
    }


def forgetting(matrix):
    """Summarize rows=post-task stages, columns=evaluated tasks, using fractions."""
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or len(a) < 2:
        raise ValueError("Expected a square post-task accuracy matrix with >= 2 tasks")
    if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("Accuracies must be finite fractions in [0, 1]")
    end = a[-1]
    diagonal = np.diag(a)
    # A signed drop can be negative when a task improves after its training stage.
    drop = diagonal[:-1] - end[:-1]
    max_drop = [max(0.0, float(a[j:, j].max() - end[j])) for j in range(len(a) - 1)]
    return {
        "final_average_accuracy": float(end.mean()),
        "post_training_drop": drop.tolist(),
        "mean_post_training_drop": float(drop.mean()),
        "max_past_drop": max_drop,
        "mean_max_past_drop": float(np.mean(max_drop)),
        "backward_transfer": float((end[:-1] - diagonal[:-1]).mean()),
    }
