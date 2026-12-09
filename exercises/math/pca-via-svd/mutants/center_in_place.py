import numpy as np


def pca_fit(X, k):
    """Fit PCA with k components to X of shape (n, d), n >= 2, 1 <= k <= min(n, d).

    Returns a dict with:
      mean                      (d,)
      components                (k, d), orthonormal rows, largest-|entry| positive
      explained_variance        (k,)  variance along each component (n - 1 denominator)
      explained_variance_ratio  (k,)  share of the total variance of X
    """
    mean = X.mean(axis=0)
    Xc = X
    Xc -= mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S ** 2 / (X.shape[0] - 1)
    comps = Vt[:k]
    # SVD signs are arbitrary: make each component's largest-|entry| positive.
    big = np.argmax(np.abs(comps), axis=1)
    signs = np.sign(comps[np.arange(k), big])
    comps = comps * signs[:, None]
    return {
        "mean": mean,
        "components": comps,
        "explained_variance": var[:k],
        "explained_variance_ratio": var[:k] / var.sum(),
    }


def pca_transform(X, model):
    """Project X (n, d) onto the components -> (n, k)."""
    return (X - model["mean"]) @ model["components"].T


def pca_inverse_transform(Z, model):
    """Map scores Z (n, k) back to the original space -> (n, d)."""
    return Z @ model["components"] + model["mean"]
