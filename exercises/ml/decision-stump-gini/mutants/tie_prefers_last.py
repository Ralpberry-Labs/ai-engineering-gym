import numpy as np

EPS = 1e-12


def gini(y):
    """Gini impurity 1 - sum_c p_c^2 of a label array. Empty -> 0.0."""
    y = np.asarray(y)
    if y.size == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / y.size
    return float(1.0 - np.sum(p ** 2))


def best_split(X, y):
    """(feature, threshold, gain) of the best x[:, f] <= t split, or (None, None, 0.0)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n, d = X.shape
    parent = gini(y)
    best = (None, None, 0.0)
    for f in range(d):
        values = np.unique(X[:, f])                     # sorted distinct values
        for t in (values[:-1] + values[1:]) / 2.0:      # midpoints
            left = X[:, f] <= t
            n_left = int(left.sum())
            child = (n_left * gini(y[left]) + (n - n_left) * gini(y[~left])) / n
            gain = parent - child
            # Strictly better only: earlier feature/threshold wins ties.
            if gain > EPS and gain >= best[2] - EPS:
                best = (f, float(t), float(gain))
    return best
