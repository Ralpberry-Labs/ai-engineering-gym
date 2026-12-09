import numpy as np


def softmax_cross_entropy(logits, y):
    """logits: (N, C) float64, y: (N,) int labels.

    Returns (loss, dlogits): loss = mean over the batch of -log softmax(logits)[y],
    dlogits = (softmax(logits) - onehot(y)) / N with shape (N, C).
    """
    N = logits.shape[0]
    rows = np.arange(N)
    z = logits - logits.max(axis=1, keepdims=True)
    log_sum = np.log(np.exp(z).sum(axis=1, keepdims=True))
    log_probs = z - log_sum
    loss = -log_probs[rows, y].mean()

    dlogits = np.exp(log_probs)
    dlogits[rows, y] -= 1.0
    dlogits /= N
    return float(loss), dlogits
