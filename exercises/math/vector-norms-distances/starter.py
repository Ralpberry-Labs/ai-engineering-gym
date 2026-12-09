import numpy as np


def l1_norm(x, axis=-1):
    """Sum of absolute values along `axis`."""
    raise NotImplementedError


def l2_norm(x, axis=-1):
    """Euclidean length along `axis`."""
    raise NotImplementedError


def linf_norm(x, axis=-1):
    """Largest absolute value along `axis`."""
    raise NotImplementedError


def pairwise_distances(a, b):
    """out[i, j] = ||a[i] - b[j]||_2. a: (n, d), b: (m, d) -> (n, m)."""
    raise NotImplementedError
