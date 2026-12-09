import math
import numpy as np


def clip_grad_norm(grads, max_norm, eps=1e-6):
    """Scale all grads by one factor so their global L2 norm is at most max_norm.

    Returns (new_grads_dict, total_norm_before_clipping).
    """
    total = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
    out = {}
    for k, g in grads.items():
        n = math.sqrt(float(np.sum(g * g)))
        out[k] = g * min(1.0, max_norm / (n + eps))
    return out, total


def lr_schedule(step, max_lr, warmup_steps, total_steps, min_lr=0.0):
    """Linear warmup to max_lr, then half-cosine decay to min_lr at total_steps."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
