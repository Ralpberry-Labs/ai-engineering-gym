import numpy as np
from aigym.harness import check, close, unchanged


def _g(y):
    if len(y) == 0:
        return 0.0
    _, c = np.unique(y, return_counts=True)
    return 1 - np.sum((c / len(y)) ** 2)


def _ref(X, y):
    best = (None, None, 0.0)
    for f in range(X.shape[1]):
        v = np.unique(X[:, f])
        for t in (v[:-1] + v[1:]) / 2:
            L = X[:, f] <= t
            gain = _g(y) - (L.sum() * _g(y[L]) + (~L).sum() * _g(y[~L])) / len(y)
            if gain > best[2] + 1e-12:
                best = (f, t, gain)
    return best


def _same(got, want, what):
    check(len(got) == 3, f"{what}: best_split must return a 3-tuple (feature, threshold, gain)")
    check(got[0] == want[0], f"{what}: chose feature {got[0]}, want {want[0]}")
    if want[1] is None:
        check(got[1] is None, f"{what}: threshold should be None, got {got[1]}")
    else:
        close(got[1], want[1], what=f"{what}: threshold")
    close(got[2], want[2], atol=1e-9, what=f"{what}: gain")


def test_gini(m):
    """gini impurity of small label sets"""
    close(m.gini(np.array([0, 0, 1, 1])), 0.5, what="gini([0,0,1,1])")
    close(m.gini(np.array([3, 3, 3])), 0.0, what="gini([3,3,3])")
    close(m.gini(np.array([0, 1, 2])), 2 / 3, what="gini([0,1,2])")
    close(m.gini(np.array([10, 10, 10, 20])), 0.375, what="gini([10,10,10,20])")
    close(m.gini(np.array([], dtype=int)), 0.0, what="gini of an empty array")


def test_tiny_split(m):
    """best split on the worked example, threshold at the midpoint"""
    X = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0], [10.0, 7.0]])
    _same(m.best_split(X, np.array([0, 0, 1, 1])), (0, 2.5, 0.5), "worked example")


def test_finds_informative_feature(m):
    """picks the one feature that separates the classes, among noise features"""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    y = (X[:, 2] > 0.3).astype(int)
    f, t, gain = m.best_split(X, y)
    check(f == 2, f"chose feature {f}; only feature 2 separates the classes")
    v = np.sort(X[:, 2])
    lo, hi = v[v <= 0.3].max(), v[v > 0.3].min()
    close(t, (lo + hi) / 2, what="threshold (midpoint between the two closest values on each side)")
    close(gain, m.gini(y), what="gain of a perfect split (equals the parent impurity)")


def test_matches_reference(m):
    """matches a brute-force search on noisy multi-class data"""
    rng = np.random.default_rng(1)
    for trial in range(4):
        X = np.round(rng.normal(size=(60, 3)), 1)
        y = rng.integers(0, 3, size=60) + (X[:, trial % 3] > 0).astype(int)
        _same(m.best_split(X, y), _ref(X, y), f"trial {trial}")


def test_size_weighting(m):
    """children are weighted by their size"""
    X = np.arange(10, dtype=float)[:, None]
    y = np.array([1, 0, 0, 0, 0, 1, 1, 1, 1, 0])
    _same(m.best_split(X, y), _ref(X, y), "size-weighted gain")


def test_ties_go_first(m):
    """equal gains go to the lowest feature, then the lowest threshold"""
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0, 1, 1, 0])
    _same(m.best_split(X, y), (0, 1.5, 0.5 - 1 / 3), "symmetric labels (thresholds 1.5 and 3.5 tie)")
    X2 = np.array([[5.0, 5.0], [5.0, 5.0], [6.0, 6.0], [6.0, 6.0]])
    _same(m.best_split(X2, np.array([0, 0, 1, 1])), (0, 5.5, 0.5), "two identical features")


def test_no_useful_split(m):
    """pure labels or constant features give (None, None, 0.0)"""
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    _same(m.best_split(X, np.array([4, 4, 4])), (None, None, 0.0), "pure labels")
    Xc = np.ones((4, 3))
    _same(m.best_split(Xc, np.array([0, 1, 0, 1])), (None, None, 0.0), "constant features")


def test_inputs_untouched(m):
    """does not modify X or y"""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 3)); y = rng.integers(0, 2, size=30)
    unchanged(m.best_split, X, y)
