import numpy as np


def dropout_forward(x, p, rng, train=True):
    """Inverted dropout. Returns (out, mask); mask entries are 0 or 1/(1-p). Eval: (x, None)."""
    raise NotImplementedError


def dropout_backward(dout, mask):
    """dL/dx = dout * mask, or dout when mask is None (eval mode)."""
    raise NotImplementedError
