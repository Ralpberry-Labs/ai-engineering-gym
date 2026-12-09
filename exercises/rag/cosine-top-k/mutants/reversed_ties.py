import numpy as np


def top_k_cosine(query: np.ndarray, matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices and cosine scores of the k rows of `matrix` most similar to `query`."""
    q = np.asarray(query, dtype=float)
    X = np.asarray(matrix, dtype=float)
    qn = np.linalg.norm(q)
    rn = np.linalg.norm(X, axis=1)
    denom = qn * rn
    dots = X @ q
    scores = np.divide(dots, denom, out=np.zeros(len(X)), where=denom > 0)
    # stable sort on -score keeps equal scores in row order (lower index first)
    order = np.argsort(scores, kind="stable")[::-1][:max(k, 0)]
    return order.astype(np.int64), scores[order]
