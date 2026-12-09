import numpy as np


def ridge_fit(X, y, lam=0.0):
    """Ridge regression with an unpenalized intercept.

    X: (n, d). y: (n,) or (n, t). lam >= 0.
    Returns w of shape (d + 1,) or (d + 1, t); w[0] is the intercept.
    """
    raise NotImplementedError


def ridge_predict(X, w):
    """X: (n, d), w from ridge_fit -> predictions (n,) or (n, t)."""
    raise NotImplementedError
