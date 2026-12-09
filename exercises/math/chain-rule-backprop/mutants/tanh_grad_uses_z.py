import numpy as np


def forward(x, W, b):
    """x: (N, D), W: (D, H), b: (H,). Returns (loss, cache).

    loss = mean(tanh(x @ W + b) ** 2) over all N * H entries.
    """
    z = x @ W + b
    a = np.tanh(z)
    loss = float(np.mean(a * a))
    cache = (x, W, a, z)
    return loss, cache


def backward(cache):
    """Returns (dx, dW, db): gradients of the loss, shaped like x, W, b."""
    x, W, a, z = cache
    n_entries = a.size                 # the mean divides by N * H
    da = 2.0 * a / n_entries           # d loss / d a
    dz = da * (1.0 - z * z)            # tanh'(z) = 1 - tanh(z)^2
    dW = x.T @ dz                      # (D, N) @ (N, H)
    db = dz.sum(axis=0)                # b was broadcast over N rows
    dx = dz @ W.T                      # (N, H) @ (H, D)
    return dx, dW, db
