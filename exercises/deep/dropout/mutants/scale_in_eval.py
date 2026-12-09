import numpy as np


def dropout_forward(x, p, rng, train=True):
    """Inverted dropout. Returns (out, mask); mask entries are 0 or 1/(1-p). Eval: (x, None)."""
    if not 0.0 <= p < 1.0:
        raise ValueError(f"dropout probability must be in [0, 1), got {p}")
    if not train:
        return x * (1.0 - p), None
    keep = rng.random(x.shape) >= p
    mask = keep / (1.0 - p)          # bool / float -> float64 array of 0 or 1/(1-p)
    return x * mask, mask


def dropout_backward(dout, mask):
    """dL/dx = dout * mask, or dout when mask is None (eval mode)."""
    if mask is None:
        return dout
    return dout * mask
