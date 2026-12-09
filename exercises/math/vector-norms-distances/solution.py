import numpy as np


def l1_norm(x, axis=-1):
    """Sum of absolute values along `axis`."""
    return np.sum(np.abs(x), axis=axis)


def l2_norm(x, axis=-1):
    """Euclidean length along `axis`."""
    return np.sqrt(np.sum(x * x, axis=axis))


def linf_norm(x, axis=-1):
    """Largest absolute value along `axis`."""
    return np.max(np.abs(x), axis=axis)


def pairwise_distances(a, b):
    """out[i, j] = ||a[i] - b[j]||_2. a: (n, d), b: (m, d) -> (n, m)."""
    a2 = np.sum(a * a, axis=1)[:, None]  # (n, 1)
    b2 = np.sum(b * b, axis=1)[None, :]  # (1, m)
    d2 = a2 + b2 - 2.0 * (a @ b.T)       # (n, m)
    # Rounding can push d2 slightly below 0 for (near-)identical points.
    return np.sqrt(np.maximum(d2, 0.0))
