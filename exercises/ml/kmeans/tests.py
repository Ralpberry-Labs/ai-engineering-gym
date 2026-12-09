import numpy as np
from aigym.harness import check, close, same_shape, unchanged

MEANS = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]])


def _blobs(seed, per=40):
    rng = np.random.default_rng(seed)
    return np.vstack([mu + rng.normal(size=(per, 2)) for mu in MEANS])


def test_assign_tiny(m):
    """nearest center by hand, ties go to the lowest index"""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0], [10.0, 1.0], [5.0, 0.0]])
    lab = m.assign(X, np.array([[1.0, 0.0], [9.0, 0.0]]))
    same_shape(lab, (5,), what="labels")
    check(np.asarray(lab).tolist() == [0, 0, 1, 1, 0],
          f"got {np.asarray(lab).tolist()}, want [0, 0, 1, 1, 0] (the last point is a tie -> index 0)")


def test_assign_matches_brute_force(m):
    """vectorized assignment matches a brute-force loop on 2000 x 20"""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 5)) * 3
    C = rng.normal(size=(20, 5)) * 3
    want = np.array([np.argmin(((C - x) ** 2).sum(1)) for x in X[:300]])
    got = np.asarray(m.assign(X, C))
    same_shape(got, (2000,), what="labels")
    check(np.array_equal(got[:300], want), f"{int(np.sum(got[:300] != want))} of 300 points got the wrong center")


def test_update_and_empty_cluster(m):
    """centers move to cluster means; an empty cluster keeps its old center"""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0], [10.0, 1.0]])
    old = np.array([[1.0, 1.0], [2.0, 2.0], [7.0, -3.0]])
    new = m.update(X, np.array([0, 0, 1, 1]), old)
    check(np.all(np.isfinite(new)), "update gave nan; an empty cluster must keep its previous center")
    close(new, np.array([[0.0, 0.5], [10.0, 0.5], [7.0, -3.0]]), what="updated centers")


def test_inertia(m):
    """inertia is the sum of squared distances to the assigned centers"""
    X = np.array([[0.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
    C = np.array([[0.0, 1.0], [0.0, 0.0]])
    close(m.inertia(X, C, np.array([0, 0, 1])), 1.0 + 1.0 + 25.0, what="inertia")


def test_kpp_init_spreads_out(m):
    """k-means++ picks rows of X, is seeded, and starts one center in each far-apart blob"""
    X = _blobs(2)
    C = m.kmeans_plus_plus_init(X, 3, np.random.default_rng(0))
    same_shape(C, (3, 2), what="initial centers")
    check(all(np.any(np.all(X == c, axis=1)) for c in C), "every initial center must be a row of X")
    C2 = m.kmeans_plus_plus_init(X, 3, np.random.default_rng(0))
    check(np.array_equal(C, C2), "the same rng seed must give the same initial centers")
    for seed in range(5):
        C = m.kmeans_plus_plus_init(X, 3, np.random.default_rng(seed))
        blobs = sorted(int(np.argmin(((MEANS - c) ** 2).sum(1))) for c in C)
        check(blobs == [0, 1, 2], f"seed {seed}: initial centers came from blobs {blobs}; "
                                  f"sample with probability proportional to squared distance")


def test_kmeans_recovers_blobs(m):
    """kmeans finds the three blob centers and reports a consistent result"""
    X = _blobs(3)
    centers, labels, J, n_iter = m.kmeans(X, 3, seed=1)
    same_shape(centers, (3, 2), what="centers")
    got = centers[np.lexsort((centers[:, 0], centers[:, 1]))]
    want = np.array([X[i * 40:(i + 1) * 40].mean(0) for i in range(3)])
    want = want[np.lexsort((want[:, 0], want[:, 1]))]
    close(got, want, rtol=1e-6, atol=1e-6, what="final centers (sorted)")
    check(np.array_equal(labels, np.argmin(((X[:, None] - centers[None]) ** 2).sum(-1), 1)),
          "returned labels do not match the returned centers; assign once more after the last update")
    close(J, float(((X - centers[labels]) ** 2).sum()), what="returned inertia")
    check(1 <= n_iter < 100, f"n_iter={n_iter}; well-separated blobs should converge quickly")


def test_stops_on_max_iter(m):
    """max_iter caps the number of iterations, and labels still match centers"""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(200, 2))  # no real clusters: converges slowly
    centers, labels, J, n_iter = m.kmeans(X, 6, seed=0, max_iter=2)
    check(n_iter == 2, f"with max_iter=2, n_iter should be 2, got {n_iter}")
    check(np.array_equal(labels, np.argmin(((X[:, None] - centers[None]) ** 2).sum(-1), 1)),
          "returned labels do not match the returned centers")
    close(J, float(((X - centers[labels]) ** 2).sum()), what="returned inertia")


def test_inputs_untouched(m):
    """does not modify X or the centers passed in"""
    X = _blobs(5, per=10)
    C = X[[0, 10, 20]].copy()
    unchanged(m.assign, X, C)
    unchanged(lambda a, c: m.update(a, np.zeros(len(a), dtype=int), c), X, C)
    unchanged(lambda a: m.kmeans(a, 3, seed=0), X)
