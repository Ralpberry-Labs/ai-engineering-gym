import numpy as np


def linear_forward(x, W, b):
    """x: (N, D), W: (D, H), b: (H,) -> y: (N, H) = x @ W + b."""
    return x @ W.T + b


def linear_backward(dout, x, W):
    """dout: (N, H) = dL/dy. Returns (dx, dW, db) with the shapes of x, W, b."""
    dx = dout @ W.T            # (N, H) @ (H, D)
    dW = x.T @ dout            # (D, N) @ (N, H)
    db = dout.sum(axis=0)      # b was broadcast over the batch
    return dx, dW, db
