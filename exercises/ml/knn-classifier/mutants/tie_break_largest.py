import numpy as np


def pairwise_sq_dists(A, B):
    """(m, n) squared Euclidean distances between rows of A (m, d) and rows of B (n, d)."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    d2 = np.sum(A ** 2, axis=1)[:, None] - 2.0 * A @ B.T + np.sum(B ** 2, axis=1)[None, :]
    return np.maximum(d2, 0.0)


def knn_predict(X_train, y_train, X_query, k=3, weighted=False):
    """Majority (or 1/dist-weighted) vote of the k nearest training points. Ties -> smallest label."""
    y_train = np.asarray(y_train)
    n = len(y_train)
    if k < 1 or k > n:
        raise ValueError("need 1 <= k <= number of training points")
    d2 = pairwise_sq_dists(X_query, X_train)
    nn = np.argsort(d2, axis=1, kind="stable")[:, :k]          # (m, k) neighbour indices
    classes, y_idx = np.unique(y_train, return_inverse=True)   # classes sorted ascending
    votes_for = y_idx[nn]                                      # (m, k) class index per neighbour
    if weighted:
        dist = np.sqrt(np.take_along_axis(d2, nn, axis=1))
        exact = dist == 0
        has_exact = exact.any(axis=1, keepdims=True)
        # Exact matches outvote everything; otherwise weight by inverse distance.
        w = np.where(has_exact, exact.astype(float), 1.0 / np.where(exact, 1.0, dist))
    else:
        w = np.ones(nn.shape)
    scores = np.zeros((len(nn), len(classes)))
    np.add.at(scores, (np.arange(len(nn))[:, None], votes_for), w)
    # argmax returns the first maximum = the smallest label, since classes are sorted.
    C = len(classes)
    return classes[C - 1 - np.argmax(scores[:, ::-1], axis=1)]
