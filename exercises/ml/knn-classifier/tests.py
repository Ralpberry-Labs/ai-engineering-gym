import numpy as np
from aigym.harness import check, close, same_shape, raises, unchanged


def _ref(Xt, yt, Xq, k, weighted):
    out = []
    for q in Xq:
        d = np.sqrt(((Xt - q) ** 2).sum(1))
        nn = np.argsort(d, kind="stable")[:k]
        votes = {}
        if weighted and np.any(d[nn] == 0):
            nn = nn[d[nn] == 0]
            ws = np.ones(len(nn))
        else:
            ws = 1 / d[nn] if weighted else np.ones(len(nn))
        for i, w in zip(nn, ws):
            votes[yt[i]] = votes.get(yt[i], 0.0) + w
        best = max(votes.values())
        out.append(min(c for c, v in votes.items() if np.isclose(v, best, rtol=1e-12, atol=0)))
    return np.array(out)


def test_pairwise_distances(m):
    """squared distances match brute force and are never negative"""
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(6, 4)), rng.normal(size=(9, 4))
    D = m.pairwise_sq_dists(A, B)
    same_shape(D, (6, 9), what="distance matrix")
    close(D, ((A[:, None] - B[None]) ** 2).sum(-1), what="squared distances")
    D2 = m.pairwise_sq_dists(A * 1e4, A * 1e4)
    check(np.all(D2 >= 0), "clip tiny negative distances caused by rounding to 0")


def test_tiny_majority(m):
    """majority vote on the worked example"""
    X = np.array([[0.0], [1.0], [2.0], [10.0]]); y = np.array([5, 5, 9, 9])
    got = m.knn_predict(X, y, np.array([[0.4], [9.0]]), k=3)
    check(np.asarray(got).tolist() == [5, 9], f"got {np.asarray(got).tolist()}, want [5, 9]")
    got1 = m.knn_predict(X, y, np.array([[1.9], [0.1]]), k=1)
    check(np.asarray(got1).tolist() == [9, 5], f"k=1: got {np.asarray(got1).tolist()}, want [9, 5] (the single nearest point)")


def test_vote_tie_smallest_label(m):
    """a tied vote returns the smallest label"""
    X = np.array([[0.0], [1.0], [2.0], [3.0]]); y = np.array([7, 3, 7, 3])
    got = m.knn_predict(X, y, np.array([[1.5], [0.0]]), k=4)
    check(np.asarray(got).tolist() == [3, 3], f"2-2 tie: got {np.asarray(got).tolist()}, want [3, 3] (smallest label)")
    got = m.knn_predict(np.array([[0.0], [1.0]]), np.array([5, 9]), np.array([[1.5]]), k=2)
    check(np.asarray(got).tolist() == [5], f"1-1 tie: got {np.asarray(got).tolist()}, want [5]")


def test_matches_reference(m):
    """unweighted predictions match a brute-force reference on random data"""
    rng = np.random.default_rng(1)
    Xt = rng.normal(size=(300, 3)); yt = rng.integers(0, 4, size=300) * 10
    Xq = rng.normal(size=(60, 3))
    for k in (1, 5, 8):
        got = np.asarray(m.knn_predict(Xt, yt, Xq, k=k))
        want = _ref(Xt, yt, Xq, k, False)
        same_shape(got, (60,), what="predictions")
        check(np.array_equal(got, want), f"k={k}: {int(np.sum(got != want))} of 60 predictions differ from the reference")


def test_weighted_inverse_distance(m):
    """weighted votes use 1/distance (not squared)"""
    Xw = np.array([[0.2], [1.0], [1.1]]); yw = np.array([0, 1, 1])
    q = np.array([[0.0]])
    check(np.asarray(m.knn_predict(Xw, yw, q, k=3)).tolist() == [1], "unweighted: two votes for label 1 should win")
    check(np.asarray(m.knn_predict(Xw, yw, q, k=3, weighted=True)).tolist() == [0],
          "weighted: 1/0.2 = 5 beats 1/1.0 + 1/1.1, so label 0 should win")
    Xs = np.array([[1.0], [1.5], [1.6]]); ys = np.array([0, 1, 1])
    got = np.asarray(m.knn_predict(Xs, ys, q, k=3, weighted=True)).tolist()
    check(got == [1], f"weighted: 1/1.5 + 1/1.6 = 1.29 beats 1/1.0, want [1], got {got}; weight by 1/dist, not 1/dist^2")


def test_weighted_random(m):
    """weighted predictions match a brute-force reference"""
    rng = np.random.default_rng(2)
    Xt = rng.normal(size=(200, 2)); yt = rng.integers(0, 3, size=200)
    Xq = rng.normal(size=(50, 2))
    got = np.asarray(m.knn_predict(Xt, yt, Xq, k=7, weighted=True))
    want = _ref(Xt, yt, Xq, 7, True)
    check(np.array_equal(got, want), f"{int(np.sum(got != want))} of 50 weighted predictions differ from the reference")


def test_exact_match(m):
    """a query equal to a training point is decided by that point when weighted"""
    X = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 5.0]]); y = np.array([2, 1, 1, 1])
    got = m.knn_predict(X, y, np.array([[0.0, 0.0]]), k=3, weighted=True)
    check(np.asarray(got).tolist() == [2], f"got {np.asarray(got).tolist()}, want [2]: distance-0 neighbours decide alone")
    Xd = np.array([[1.0], [1.0], [1.0], [1.2]]); yd = np.array([3, 1, 3, 1])  # duplicated rows
    got = m.knn_predict(Xd, yd, np.array([[1.0]]), k=4, weighted=True)
    check(np.asarray(got).tolist() == [3], f"three exact matches (labels 3, 1, 3): got {np.asarray(got).tolist()}, "
                                           f"want [3]; each exact match votes with weight 1")


def test_bad_k_and_inputs(m):
    """k out of range raises ValueError; inputs are not modified"""
    X = np.array([[0.0], [1.0]]); y = np.array([0, 1])
    raises(ValueError, m.knn_predict, X, y, X, 3)
    raises(ValueError, m.knn_predict, X, y, X, 0)
    rng = np.random.default_rng(3)
    Xt, Xq, yt = rng.normal(size=(20, 2)), rng.normal(size=(5, 2)), rng.integers(0, 2, size=20)
    unchanged(lambda a, b, c: m.knn_predict(a, b, c, k=3, weighted=True), Xt, yt, Xq)
