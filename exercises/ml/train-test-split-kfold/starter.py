import numpy as np


def train_test_split(n, test_size=0.25, seed=0):
    """Return (train_idx, test_idx): a seeded shuffle of range(n), ceil(test_size*n) rows in test."""
    raise NotImplementedError


def stratified_kfold(y, k=5, seed=0):
    """Yield k pairs (train_idx, val_idx), sorted, with balanced classes in every fold."""
    raise NotImplementedError
