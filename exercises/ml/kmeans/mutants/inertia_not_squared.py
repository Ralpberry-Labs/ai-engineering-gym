import numpy as np


def _sq_dists(X, centers):
    """(n, k) squared distances via |x|^2 - 2 x.c + |c|^2."""
    d2 = (np.sum(X ** 2, axis=1)[:, None] - 2.0 * X @ centers.T
          + np.sum(centers ** 2, axis=1)[None, :])
    return np.maximum(d2, 0.0)  # rounding can give tiny negatives


def kmeans_plus_plus_init(X, k, rng):
    """(k, d) starting centers picked from X with D^2 sampling, using the Generator rng."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    d2 = np.sum((X - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        idx = rng.choice(n, p=d2 / d2.sum())
        centers.append(X[idx])
        d2 = np.minimum(d2, np.sum((X - X[idx]) ** 2, axis=1))
    return np.array(centers)


def assign(X, centers):
    """Index of the nearest center for each row, shape (n,). Ties go to the lowest index."""
    return np.argmin(_sq_dists(np.asarray(X, dtype=float), np.asarray(centers, dtype=float)), axis=1)


def update(X, labels, centers):
    """Mean of each cluster, shape (k, d). An empty cluster keeps its previous center."""
    new = np.array(centers, dtype=float)  # copy, so empty clusters keep their old center
    for j in range(new.shape[0]):
        members = X[labels == j]
        if len(members):
            new[j] = members.mean(axis=0)
    return new


def inertia(X, centers, labels):
    """Sum of squared distances from each point to its assigned center."""
    return float(np.sum(np.linalg.norm(X - centers[labels], axis=1)))


def kmeans(X, k, seed=0, max_iter=100, tol=1e-6):
    """Return (centers, labels, inertia, n_iter)."""
    X = np.asarray(X, dtype=float)
    centers = kmeans_plus_plus_init(X, k, np.random.default_rng(seed))
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        labels = assign(X, centers)
        new = update(X, labels, centers)
        shift = np.max(np.linalg.norm(new - centers, axis=1))
        centers = new
        if shift <= tol:
            break
    labels = assign(X, centers)  # labels must match the returned centers
    return centers, labels, inertia(X, centers, labels), n_iter
