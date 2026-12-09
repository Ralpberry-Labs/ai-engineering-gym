import math
import numpy as np


def clip_grad_norm(grads, max_norm, eps=1e-6):
    """Scale all grads by one factor so their global L2 norm is at most max_norm.

    Returns (new_grads_dict, total_norm_before_clipping).
    """
    raise NotImplementedError


def lr_schedule(step, max_lr, warmup_steps, total_steps, min_lr=0.0):
    """Linear warmup to max_lr, then half-cosine decay to min_lr at total_steps."""
    raise NotImplementedError
