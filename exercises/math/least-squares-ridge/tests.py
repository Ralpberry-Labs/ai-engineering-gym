import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _ref(X, y, lam):
    A = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
    P = np.eye(A.shape[1])
    P[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + lam * P, A.T @ y)


def _data(seed, n=30, d=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)) * 2 + 1
    w = rng.normal(size=d)
    y = 5.0 + X @ w + rng.normal(size=n) * 0.3
    return X, y


def test_exact_fit(m):
    """recovers intercept and weights from noise-free data"""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 2))
    y = 3.0 + 2.0 * X[:, 0] - 1.0 * X[:, 1]
    close(m.ridge_fit(X, y), np.array([3.0, 2.0, -1.0]), what="w for y = 3 + 2 x1 - x2")


def test_matches_lstsq(m):
    """with lam = 0 it equals ordinary least squares"""
    X, y = _data(1)
    A = np.concatenate([np.ones((30, 1)), X], axis=1)
    want = np.linalg.lstsq(A, y, rcond=None)[0]
    w = m.ridge_fit(X, y)
    same_shape(w, (5,), what="w")
    close(w, want, rtol=1e-6, what="w (lam = 0)")


def test_ridge_closed_form(m):
    """with lam > 0 it solves (A^T A + lam P) w = A^T y (centered data)"""
    X, y = _data(2)
    X, y = X - X.mean(axis=0), y - y.mean()
    w = m.ridge_fit(X, y, lam=2.5)
    close(w, _ref(X, y, 2.5), what="w (lam = 2.5) on centered data")
    close(w[0], 0.0, atol=1e-9, what="intercept on centered data")


def test_intercept_not_shrunk(m):
    """a huge lam shrinks the weights to 0 but leaves the intercept at mean(y)"""
    X, y = _data(3)
    w = m.ridge_fit(X, y, lam=1e9)
    close(w[1:], np.zeros(4), atol=1e-5, what="weights with lam = 1e9")
    close(w[0], y.mean(), rtol=1e-4, what="intercept with lam = 1e9 (do not penalize w[0])")


def test_shrinks_with_lam(m):
    """the weight norm shrinks as lam grows"""
    X, y = _data(4)
    norms = [np.linalg.norm(m.ridge_fit(X, y, lam=lam)[1:]) for lam in (0.0, 1.0, 10.0, 100.0)]
    check(all(a > b for a, b in zip(norms, norms[1:])),
          f"||w[1:]|| should strictly decrease as lam grows; got {np.round(norms, 4).tolist()}")


def test_multi_target(m):
    """fits several targets at once, column by column"""
    X, y = _data(5)
    Y = np.stack([y, -2 * y + 1, X[:, 0]], axis=1)
    W = m.ridge_fit(X, Y, lam=0.7)
    same_shape(W, (5, 3), what="w for y of shape (30, 3)")
    for j in range(3):
        close(W[:, j], _ref(X, Y[:, j], 0.7), what=f"column {j} of w")


def test_predict(m):
    """ridge_predict adds the intercept to X @ w[1:]"""
    X, y = _data(6)
    w = _ref(X, y, 1.0)
    close(m.ridge_predict(X, w), w[0] + X @ w[1:], what="ridge_predict")
    W = np.stack([w, 2 * w], axis=1)
    close(m.ridge_predict(X[:3], W), W[0] + X[:3] @ W[1:], what="ridge_predict with 2 targets")


def test_never_inverts(m):
    """solves the system without np.linalg.inv"""
    X, y = _data(7)
    orig = np.linalg.inv

    def forbidden(*a, **k):
        raise AssertionError("np.linalg.inv was called; use np.linalg.solve instead")

    np.linalg.inv = forbidden
    try:
        w = m.ridge_fit(X, y, lam=1.0)
    finally:
        np.linalg.inv = orig
    close(w, _ref(X, y, 1.0), what="w (lam = 1)")


def test_input_untouched(m):
    """does not modify X or y"""
    X, y = _data(8)
    unchanged(lambda a, b: m.ridge_fit(a, b, lam=0.5), X, y)
