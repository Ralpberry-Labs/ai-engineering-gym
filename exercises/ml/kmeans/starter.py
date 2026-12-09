import numpy as np


def kmeans_plus_plus_init(X, k, rng):
    """(k, d) starting centers picked from X with D^2 sampling, using the Generator rng."""
    raise NotImplementedError


def assign(X, centers):
    """Index of the nearest center for each row, shape (n,). Ties go to the lowest index."""
    raise NotImplementedError


def update(X, labels, centers):
    """Mean of each cluster, shape (k, d). An empty cluster keeps its previous center."""
    raise NotImplementedError


def inertia(X, centers, labels):
    """Sum of squared distances from each point to its assigned center."""
    raise NotImplementedError


def kmeans(X, k, seed=0, max_iter=100, tol=1e-6):
    """Return (centers, labels, inertia, n_iter)."""
    raise NotImplementedError
