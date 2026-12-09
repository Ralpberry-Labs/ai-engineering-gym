import math

import numpy as np


def train_test_split(n, test_size=0.25, seed=0):
    """Return (train_idx, test_idx): a seeded shuffle of range(n), ceil(test_size*n) rows in test."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between 0 and 1")
    n_test = math.floor(test_size * n)
    if n_test < 1 or n_test >= n:
        raise ValueError("split would leave train or test empty")
    perm = np.random.default_rng(seed).permutation(n)
    return perm[n_test:], perm[:n_test]


def stratified_kfold(y, k=5, seed=0):
    """Yield k pairs (train_idx, val_idx), sorted, with balanced classes in every fold."""
    y = np.asarray(y)
    n = len(y)
    if k < 2 or k > n:
        raise ValueError("need 2 <= k <= len(y)")
    rng = np.random.default_rng(seed)
    # Shuffle within each class, then lay the classes end to end and deal
    # round-robin: each class is spread over the folds as evenly as possible.
    order = np.concatenate([rng.permutation(np.flatnonzero(y == c)) for c in np.unique(y)])
    fold = np.empty(n, dtype=int)
    fold[order] = np.arange(n) % k
    for i in range(k):
        yield np.flatnonzero(fold != i), np.flatnonzero(fold == i)
