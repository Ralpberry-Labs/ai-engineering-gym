import numpy as np


def pca_fit(X, k):
    """Fit PCA with k components to X of shape (n, d), n >= 2, 1 <= k <= min(n, d).

    Returns a dict with:
      mean                      (d,)
      components                (k, d), orthonormal rows, largest-|entry| positive
      explained_variance        (k,)  variance along each component (n - 1 denominator)
      explained_variance_ratio  (k,)  share of the total variance of X
    """
    raise NotImplementedError


def pca_transform(X, model):
    """Project X (n, d) onto the components -> (n, k)."""
    raise NotImplementedError


def pca_inverse_transform(Z, model):
    """Map scores Z (n, k) back to the original space -> (n, d)."""
    raise NotImplementedError
