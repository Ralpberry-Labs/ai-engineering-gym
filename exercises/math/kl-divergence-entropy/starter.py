import numpy as np


def entropy(p, axis=-1):
    """H(p) = -sum p log p along `axis`, in nats, with 0 log 0 = 0."""
    raise NotImplementedError


def cross_entropy(p, q, axis=-1, eps=1e-12):
    """H(p, q) = -sum p log max(q, eps) along `axis`. Terms with p == 0 are 0."""
    raise NotImplementedError


def kl_divergence(p, q, axis=-1, eps=1e-12):
    """KL(p || q) = sum p (log p - log max(q, eps)) along `axis`."""
    raise NotImplementedError
