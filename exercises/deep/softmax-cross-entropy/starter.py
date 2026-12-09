import numpy as np


def softmax_cross_entropy(logits, y):
    """logits: (N, C) float64, y: (N,) int labels.

    Returns (loss, dlogits): loss = mean over the batch of -log softmax(logits)[y],
    dlogits = (softmax(logits) - onehot(y)) / N with shape (N, C).
    """
    raise NotImplementedError
