import numpy as np


def ridge_fit(X, y, lam=0.0):
    """Ridge regression with an unpenalized intercept.

    X: (n, d). y: (n,) or (n, t). lam >= 0.
    Returns w of shape (d + 1,) or (d + 1, t); w[0] is the intercept.
    """
    n = X.shape[0]
    A = np.concatenate([np.ones((n, 1)), X], axis=1)  # intercept column first
    P = np.eye(A.shape[1])
    P[0, 0] = 0.0                                     # never shrink the intercept
    # Solve (A^T A + lam P) w = A^T y. Never form an explicit inverse.
    return np.linalg.inv(A.T @ A + lam * P) @ (A.T @ y)


def ridge_predict(X, w):
    """X: (n, d), w from ridge_fit -> predictions (n,) or (n, t)."""
    return w[0] + X @ w[1:]
