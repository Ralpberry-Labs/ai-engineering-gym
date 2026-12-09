import numpy as np


def pairwise_sq_dists(A, B):
    """(m, n) squared Euclidean distances between rows of A (m, d) and rows of B (n, d)."""
    raise NotImplementedError


def knn_predict(X_train, y_train, X_query, k=3, weighted=False):
    """Majority (or 1/dist-weighted) vote of the k nearest training points. Ties -> smallest label."""
    raise NotImplementedError
