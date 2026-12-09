import numpy as np


def linear_forward(x, W, b):
    """x: (N, D), W: (D, H), b: (H,) -> y: (N, H) = x @ W + b."""
    raise NotImplementedError


def linear_backward(dout, x, W):
    """dout: (N, H) = dL/dy. Returns (dx, dW, db) with the shapes of x, W, b."""
    raise NotImplementedError
