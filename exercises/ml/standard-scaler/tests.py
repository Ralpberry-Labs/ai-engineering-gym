import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def test_tiny_example(m):
    """matches the worked example by hand"""
    sc = m.StandardScaler().fit(np.array([[1.0, 5.0], [3.0, 5.0]]))
    close(sc.mean_, np.array([2.0, 5.0]), what="mean_")
    close(sc.scale_, np.array([1.0, 1.0]), what="scale_")
    close(sc.transform(np.array([[5.0, 7.0]])), np.array([[3.0, 2.0]]), what="transform([[5, 7]])")


def test_fit_returns_self_and_shapes(m):
    """fit returns self; mean_ and scale_ have shape (d,)"""
    X = np.random.default_rng(0).normal(size=(20, 4))
    sc = m.StandardScaler()
    out = sc.fit(X)
    check(out is sc, "fit must return self so calls can be chained")
    same_shape(sc.mean_, (4,), what="mean_")
    same_shape(sc.scale_, (4,), what="scale_")
    same_shape(sc.transform(X[:3]), (3, 4), what="transform(X[:3])")


def test_training_columns_standardized(m):
    """scaled training data has mean 0 and population std 1 per column"""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(7, 3)) * np.array([1.0, 10.0, 0.1]) + np.array([5.0, -3.0, 100.0])
    Z = m.StandardScaler().fit_transform(X)
    close(Z.mean(axis=0), np.zeros(3), atol=1e-9, what="column means after scaling")
    close(Z.std(axis=0), np.ones(3), what="column std (ddof=0) after scaling; use the population std")


def test_test_data_uses_train_stats(m):
    """transform on new data uses the frozen training statistics (no leakage)"""
    rng = np.random.default_rng(2)
    X_train = rng.normal(size=(50, 3))
    X_test = rng.normal(size=(10, 3)) * 3 + 4  # shifted distribution
    sc = m.StandardScaler().fit(X_train)
    mu, sd = sc.mean_.copy(), sc.scale_.copy()
    want = (X_test - X_train.mean(0)) / X_train.std(0)
    close(sc.transform(X_test), want,
          what="transform(X_test); it must use mean/std from fit, not from X_test")
    close(sc.mean_, mu, what="mean_ after transform (transform must not refit)")
    close(sc.scale_, sd, what="scale_ after transform (transform must not refit)")


def test_constant_column(m):
    """a constant column maps to zeros, not nan"""
    X = np.array([[1.0, 7.0], [2.0, 7.0], [4.0, 7.0]])
    sc = m.StandardScaler().fit(X)
    Z = sc.transform(X)
    check(np.all(np.isfinite(Z)), "constant column gave nan/inf; replace a std of 0 with 1")
    close(Z[:, 1], np.zeros(3), what="scaled constant column")
    close(sc.scale_[1], 1.0, what="scale_ for a constant column")


def test_inverse_round_trip(m):
    """inverse_transform(transform(X)) gives X back"""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 5)) * 4 - 2
    X[:, 2] = 3.0
    sc = m.StandardScaler().fit(X)
    X_new = rng.normal(size=(6, 5))
    close(sc.inverse_transform(sc.transform(X_new)), X_new, what="round trip on new data")


def test_integer_input(m):
    """integer arrays give float results"""
    X = np.array([[1, 2], [3, 6]])
    Z = m.StandardScaler().fit_transform(X)
    close(Z, np.array([[-1.0, -1.0], [1.0, 1.0]]), what="fit_transform of an int array")


def test_inputs_untouched(m):
    """fit, transform and inverse_transform do not modify their input"""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(8, 3)) + 5
    sc = m.StandardScaler()
    unchanged(sc.fit, X, what="X passed to fit")
    unchanged(sc.transform, X, what="X passed to transform")
    unchanged(sc.inverse_transform, X, what="Z passed to inverse_transform")
