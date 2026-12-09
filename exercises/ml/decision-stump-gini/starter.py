import numpy as np


def gini(y):
    """Gini impurity 1 - sum_c p_c^2 of a label array. Empty -> 0.0."""
    raise NotImplementedError


def best_split(X, y):
    """(feature, threshold, gain) of the best x[:, f] <= t split, or (None, None, 0.0)."""
    raise NotImplementedError
