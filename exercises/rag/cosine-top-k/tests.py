import numpy as np
from aigym.harness import check, close, unchanged


def _ref(q, X, k):
    qn = np.linalg.norm(q)
    rn = np.linalg.norm(X, axis=1)
    s = np.zeros(len(X))
    ok = (rn > 0) & (qn > 0)
    s[ok] = (X[ok] @ q) / (rn[ok] * qn)
    order = np.lexsort((np.arange(len(X)), -s))[:k]
    return order, s[order]


def _data(seed, n=500, d=32):
    rng = np.random.default_rng(seed)
    return rng.normal(size=d), rng.normal(size=(n, d)) * rng.uniform(0.1, 10, size=(n, 1))


def test_small_example(m):
    """picks the right rows and scores on a 2-D example"""
    q = np.array([1.0, 0.0])
    X = np.array([[0.0, 2.0], [3.0, 0.0], [1.0, 1.0]])
    idx, sc = m.top_k_cosine(q, X, 2)
    check(list(np.asarray(idx)) == [1, 2], f"indices {list(idx)}, want [1, 2]")
    close(sc, np.array([1.0, np.sqrt(0.5)]), what="scores")


def test_output_types(m):
    """returns an int index array and a float score array of length k"""
    q, X = _data(0, 50, 8)
    idx, sc = m.top_k_cosine(q, X, 5)
    idx, sc = np.asarray(idx), np.asarray(sc)
    check(idx.shape == (5,) and sc.shape == (5,), f"shapes {idx.shape} and {sc.shape}, want (5,) and (5,)")
    check(idx.dtype.kind in "iu", f"indices must be integers, got dtype {idx.dtype}")
    check(np.all(np.diff(sc) <= 0), f"scores must be sorted highest first; got {sc}")


def test_random_matches_brute_force(m):
    """matches brute-force cosine on 500 random vectors of mixed length"""
    q, X = _data(1)
    idx, sc = m.top_k_cosine(q, X, 10)
    want_i, want_s = _ref(q, X, 10)
    check(list(np.asarray(idx)) == list(want_i), f"indices {list(idx)}\n  want {list(want_i)}")
    close(sc, want_s, what="cosine scores")


def test_scale_invariant(m):
    """scaling the query does not change the scores"""
    q, X = _data(2, 100, 16)
    a = m.top_k_cosine(q, X, 7)
    b = m.top_k_cosine(q * 1000.0, X, 7)
    check(list(np.asarray(a[0])) == list(np.asarray(b[0])), "scaling the query changed the ranking")
    close(b[1], a[1], what="scores after scaling the query by 1000")


def test_ties_lower_index_first(m):
    """equal scores are ordered by lower row index"""
    q = np.array([1.0, 1.0])
    X = np.array([[0.0, 1.0], [2.0, 2.0], [1.0, 0.0], [5.0, 5.0], [0.0, 3.0]])
    idx, _ = m.top_k_cosine(q, X, 5)
    check(list(np.asarray(idx)) == [1, 3, 0, 2, 4], f"got order {list(idx)}, want [1, 3, 0, 2, 4]")


def test_zero_vectors(m):
    """zero rows and a zero query score 0, never nan"""
    q = np.array([0.0, 1.0, 0.0])
    X = np.array([[0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 2.0, 0.0]])
    idx, sc = m.top_k_cosine(q, X, 3)
    check(list(np.asarray(idx)) == [2, 0, 1], f"got order {list(idx)}, want [2, 0, 1]")
    close(sc, np.array([1.0, 0.0, -1.0]), what="scores with a zero row")
    idx, sc = m.top_k_cosine(np.zeros(3), X, 2)
    close(sc, np.zeros(2), what="scores for a zero query")


def test_k_bounds(m):
    """k larger than N returns N rows; k == 0 returns nothing"""
    q, X = _data(3, 6, 4)
    idx, sc = m.top_k_cosine(q, X, 50)
    check(len(idx) == 6 and len(sc) == 6, f"k=50 with N=6 returned {len(idx)} rows, want 6")
    idx, sc = m.top_k_cosine(q, X, 0)
    check(len(idx) == 0 and len(sc) == 0, f"k=0 returned {len(idx)} rows, want 0")


def test_inputs_untouched(m):
    """does not modify query or matrix"""
    q, X = _data(4, 20, 5)
    unchanged(lambda a, b: m.top_k_cosine(a, b, 3), q, X)
