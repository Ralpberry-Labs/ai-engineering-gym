import numpy as np


def _xlogy(x, y):
    """x * log(y), defined as 0 wherever x == 0 (even if y == 0)."""
    safe_y = np.where(x > 0, y, 1.0)
    return np.where(x > 0, x * np.log(safe_y), 0.0)


def entropy(p, axis=-1):
    """H(p) = -sum p log p along `axis`, in nats, with 0 log 0 = 0."""
    return 0.0 - np.sum(_xlogy(p, p), axis=axis)


def cross_entropy(p, q, axis=-1, eps=1e-12):
    """H(p, q) = -sum p log max(q, eps) along `axis`. Terms with p == 0 are 0."""
    return -np.sum(_xlogy(p, np.maximum(q, eps)), axis=axis)


def kl_divergence(p, q, axis=-1, eps=1e-12):
    """KL(p || q) = sum p (log p - log max(q, eps)) along `axis`."""
    return cross_entropy(p, q, axis=axis, eps=eps) - entropy(p, axis=axis)
