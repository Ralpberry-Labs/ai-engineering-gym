import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _ref_pd(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


X = np.array([[3.0, -4.0], [-1.0, 0.5]])


def test_l1(m):
    """L1 norm sums absolute values"""
    close(m.l1_norm(X), np.array([7.0, 1.5]), what="l1_norm")


def test_l2(m):
    """L2 norm is the Euclidean length"""
    close(m.l2_norm(X), np.array([5.0, np.sqrt(1.25)]), what="l2_norm")


def test_linf(m):
    """L-infinity norm is the largest absolute value"""
    close(m.linf_norm(X), np.array([4.0, 1.0]), what="linf_norm")


def test_norms_any_axis(m):
    """norms reduce the requested axis on a 3-D array"""
    x = np.random.default_rng(0).normal(size=(3, 4, 5))
    for ax in (0, 1, -1):
        close(m.l1_norm(x, axis=ax), np.abs(x).sum(axis=ax), what=f"l1_norm(axis={ax})")
        close(m.l2_norm(x, axis=ax), np.sqrt((x ** 2).sum(axis=ax)), what=f"l2_norm(axis={ax})")
        close(m.linf_norm(x, axis=ax), np.abs(x).max(axis=ax), what=f"linf_norm(axis={ax})")


def test_pairwise_small(m):
    """pairwise distances on a hand-checked example"""
    a = np.array([[0.0, 0.0], [3.0, 4.0]])
    b = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    want = np.array([[0.0, 1.0, 3.0], [5.0, np.sqrt(20.0), 4.0]])
    close(m.pairwise_distances(a, b), want, what="pairwise_distances")


def test_pairwise_random(m):
    """matches a brute-force reference when n != m"""
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(6, 3)), rng.normal(size=(4, 3)) * 2
    d = m.pairwise_distances(a, b)
    same_shape(d, (6, 4), what="pairwise_distances(a(6,3), b(4,3))")
    close(d, _ref_pd(a, b), what="pairwise_distances")


def test_self_distance_never_nan(m):
    """a point vs itself gives 0, never nan (clamp before sqrt)"""
    rng = np.random.default_rng(2)
    a = 100.0 + rng.normal(size=(64, 16))
    d = m.pairwise_distances(a, a)
    check(np.all(np.isfinite(d)),
          f"{int(np.sum(~np.isfinite(d)))} nan/inf distances: rounding made some squared "
          "distances slightly negative; clamp them at 0 before np.sqrt")
    check(np.all(d >= 0), "distances must be >= 0")
    check(np.max(np.abs(np.diag(d))) < 1e-3,
          f"diagonal should be ~0, largest is {np.max(np.abs(np.diag(d))):.3g}")
    off = ~np.eye(64, dtype=bool)
    close(d[off], _ref_pd(a, a)[off], rtol=1e-6, what="off-diagonal distances")


def test_input_untouched(m):
    """does not modify the caller's arrays"""
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(5, 3)), rng.normal(size=(2, 3))
    unchanged(m.pairwise_distances, a, b)
    unchanged(m.l2_norm, a)
