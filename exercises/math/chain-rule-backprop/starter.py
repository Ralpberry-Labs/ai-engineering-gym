import numpy as np


def forward(x, W, b):
    """x: (N, D), W: (D, H), b: (H,). Returns (loss, cache).

    loss = mean(tanh(x @ W + b) ** 2) over all N * H entries.
    """
    raise NotImplementedError


def backward(cache):
    """Returns (dx, dW, db): gradients of the loss, shaped like x, W, b."""
    raise NotImplementedError
