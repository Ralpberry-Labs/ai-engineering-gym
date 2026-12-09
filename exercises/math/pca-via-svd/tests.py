import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _data(seed, n=40, d=5):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) * np.array([3.0, 2.0, 1.0, 0.5, 0.2][:d])
    return rng.normal(size=(n, d)) @ A.T + rng.normal(size=d) * 4


def _ref(X, k):
    Xc = X - X.mean(axis=0)
    cov = Xc.T @ Xc / (X.shape[0] - 1)
    w, V = np.linalg.eigh(cov)
    w, V = w[::-1], V[:, ::-1].T
    big = np.argmax(np.abs(V), axis=1)
    V = V * np.sign(V[np.arange(len(V)), big])[:, None]
    return V[:k], w[:k], w[:k] / w.sum()


def test_points_on_a_line(m):
    """recovers the direction of points on a line"""
    t = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    X = np.stack([1 + t, 1 + 2 * t], axis=1)
    model = m.pca_fit(X, 1)
    close(model["mean"], np.array([1.0, 1.0]), what="mean")
    close(model["components"], np.array([[1.0, 2.0]]) / np.sqrt(5), what="components")
    close(model["explained_variance"], np.array([12.5]), what="explained_variance")
    close(model["explained_variance_ratio"], np.array([1.0]), what="explained_variance_ratio")


def test_shapes_and_orthonormal(m):
    """outputs have the right shapes and components are orthonormal"""
    X = _data(0, n=30, d=5)
    model = m.pca_fit(X, 3)
    same_shape(model["mean"], (5,), what="mean")
    same_shape(model["components"], (3, 5), what="components")
    same_shape(model["explained_variance"], (3,), what="explained_variance")
    same_shape(model["explained_variance_ratio"], (3,), what="explained_variance_ratio")
    C = model["components"]
    close(C @ C.T, np.eye(3), atol=1e-10, what="components @ components.T")


def test_matches_covariance(m):
    """components and variances match the covariance eigendecomposition"""
    X = _data(1)
    model = m.pca_fit(X, 3)
    V, w, _ = _ref(X, 3)
    close(model["components"], V, atol=1e-8, what="components (sign-normalized)")
    close(model["explained_variance"], w, what="explained_variance (n - 1 denominator)")


def test_variance_ratio(m):
    """ratios use the total variance of X, not just the top k"""
    X = _data(2)
    _, _, r = _ref(X, 5)
    close(m.pca_fit(X, 5)["explained_variance_ratio"].sum(), 1.0, what="sum of ratios with k = d")
    close(m.pca_fit(X, 2)["explained_variance_ratio"], r[:2],
          what="explained_variance_ratio with k = 2 (divide by the total over all directions)")


def test_sign_convention(m):
    """each component's largest-|entry| is positive, even for negated data"""
    X = _data(3)
    for data in (X, -X):
        C = m.pca_fit(data, 4)["components"]
        big = C[np.arange(4), np.argmax(np.abs(C), axis=1)]
        check(np.all(big > 0), f"largest-|entry| of each component must be positive; got {np.round(big, 4)}")
    close(m.pca_fit(-X, 4)["components"], m.pca_fit(X, 4)["components"], atol=1e-8,
          what="components of -X vs X")


def test_transform_and_inverse(m):
    """transform projects, inverse maps back, full rank round-trips exactly"""
    X = _data(4, n=25, d=4)
    full = m.pca_fit(X, 4)
    close(m.pca_inverse_transform(m.pca_transform(X, full), full), X, atol=1e-9,
          what="inverse_transform(transform(X)) with k = d")
    part = m.pca_fit(X, 2)
    Z = m.pca_transform(X, part)
    same_shape(Z, (25, 2), what="transform output")
    close(Z, (X - X.mean(axis=0)) @ part["components"].T, what="transform(X)")
    R = m.pca_inverse_transform(Z, part)
    S = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    close(np.sum((X - R) ** 2), np.sum(S[2:] ** 2), what="reconstruction error (sum of discarded S^2)")


def test_input_untouched(m):
    """does not modify X"""
    X = _data(5)
    unchanged(lambda A: m.pca_fit(A, 2), X)
