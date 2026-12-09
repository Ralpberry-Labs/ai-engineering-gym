import numpy as np
from aigym.harness import check, close, raises

C2 = np.array([[0.0, 0.0], [10.0, 0.0]])
X4 = np.array([[1.0, 0.0], [9.0, 1.0], [0.0, 2.0], [11.0, -1.0]])


def _brute(X, Q, k):
    S = Q @ X.T
    ids = np.full((len(Q), k), -1)
    sc = np.full((len(Q), k), -np.inf)
    for r in range(len(Q)):
        o = np.lexsort((np.arange(len(X)), -S[r]))[:k]
        ids[r, :len(o)] = o
        sc[r, :len(o)] = S[r, o]
    return ids, sc


def _clustered(seed, n=600, d=8, c=12):
    rng = np.random.default_rng(seed)
    cents = rng.normal(size=(c, d)) * 4
    X = cents[rng.integers(0, c, size=n)] + rng.normal(size=(n, d))
    Q = cents[rng.integers(0, c, size=25)] + rng.normal(size=(25, d))
    return cents, X, Q


def test_assign_to_lists(m):
    """vectors go to the list of their nearest centroid"""
    idx = m.IVFIndex(C2)
    ids = np.asarray(idx.add(X4))
    check(list(ids) == [0, 1, 2, 3], f"add returned ids {list(ids)}, want [0, 1, 2, 3]")
    l0, l1 = list(np.asarray(idx.list_ids(0))), list(np.asarray(idx.list_ids(1)))
    check(l0 == [0, 2] and l1 == [1, 3], f"lists are {l0} and {l1}, want [0, 2] and [1, 3]")


def test_ids_continue_across_adds(m):
    """ids keep counting across add calls"""
    idx = m.IVFIndex(C2)
    idx.add(X4[:2])
    ids = np.asarray(idx.add(X4[2:]))
    check(list(ids) == [2, 3], f"second add returned ids {list(ids)}, want [2, 3]")
    check(list(np.asarray(idx.list_ids(1))) == [1, 3], f"list 1 is {list(idx.list_ids(1))}, want [1, 3]")
    got, _ = idx.search(np.array([[10.0, 0.0]]), k=2, nprobe=2)
    check(list(np.asarray(got)[0]) == [3, 1], f"search returned ids {list(np.asarray(got)[0])}, want [3, 1]")


def test_small_search(m):
    """searches only the probed list and pads missing slots"""
    idx = m.IVFIndex(C2)
    idx.add(X4)
    ids, sc = idx.search(np.array([[10.0, 0.0]]), k=3, nprobe=1)
    ids, sc = np.asarray(ids), np.asarray(sc)
    check(ids.shape == (1, 3) and sc.shape == (1, 3), f"shapes {ids.shape}, {sc.shape}; want (1, 3) twice")
    check(ids.dtype == np.int64, f"ids dtype {ids.dtype}, want int64")
    check(list(ids[0]) == [3, 1, -1], f"ids {list(ids[0])}, want [3, 1, -1]")
    close(sc[0, :2], np.array([110.0, 90.0]), what="scores")
    check(sc[0, 2] == -np.inf, f"padded score is {sc[0, 2]}, want -inf")


def test_probe_by_l2_distance(m):
    """lists are probed by L2 distance to the centroid, not inner product"""
    idx = m.IVFIndex(np.array([[1.0, 0.0], [10.0, 0.0]]))
    idx.add(np.array([[1.5, 0.2], [9.0, 0.0]]))
    ids, _ = idx.search(np.array([[2.0, 0.0]]), k=1, nprobe=1)
    got = int(np.asarray(ids)[0, 0])
    check(got == 0, f"got id {got}, want 0: centroid 0 is at L2 distance 1, centroid 1 at 8")


def test_all_lists_equals_brute_force(m):
    """nprobe = number of lists gives exact brute-force results"""
    cents, X, Q = _clustered(0)
    idx = m.IVFIndex(cents)
    idx.add(X[:300])
    idx.add(X[300:])
    ids, sc = idx.search(Q, k=10, nprobe=12)
    want_i, want_s = _brute(X, Q, 10)
    check(np.array_equal(np.asarray(ids), want_i), "nprobe=C must equal brute force; ids differ")
    close(sc, want_s, what="scores with nprobe=C")
    ids, _ = idx.search(Q, k=10, nprobe=99)
    check(np.array_equal(np.asarray(ids), want_i), "nprobe > C must also probe every list")


def test_more_probes_never_worse(m):
    """the best score never drops as nprobe grows"""
    cents, X, Q = _clustered(1)
    idx = m.IVFIndex(cents)
    idx.add(X)
    prev = np.full(len(Q), -np.inf)
    for p in (1, 2, 4, 8, 12):
        _, sc = idx.search(Q, k=5, nprobe=p)
        top = np.asarray(sc)[:, 0]
        check(np.all(top >= prev - 1e-9), f"nprobe={p}: some top-1 scores got worse than with fewer probes")
        prev = top


def test_ties_and_padding(m):
    """duplicate vectors rank by lower id; an empty index returns all padding"""
    idx = m.IVFIndex(C2)
    idx.add(np.array([[2.0, 1.0], [5.0, 0.0], [2.0, 1.0]]))
    ids, _ = idx.search(np.array([[1.0, 0.5]]), k=4, nprobe=2)
    check(list(np.asarray(ids)[0]) == [1, 0, 2, -1], f"got {list(np.asarray(ids)[0])}, want [1, 0, 2, -1]")
    empty = m.IVFIndex(C2)
    ids, sc = empty.search(np.zeros((2, 2)), k=2)
    check(np.all(np.asarray(ids) == -1) and np.all(np.asarray(sc) == -np.inf),
          "searching an empty index must return ids -1 and scores -inf")


def test_bad_nprobe_and_inputs_untouched(m):
    """nprobe < 1 raises ValueError; given arrays are not modified"""
    cents, X, Q = _clustered(2, n=50)
    c0, x0, q0 = cents.copy(), X.copy(), Q.copy()
    idx = m.IVFIndex(cents)
    idx.add(X)
    idx.search(Q, k=3, nprobe=3)
    check(np.array_equal(cents, c0) and np.array_equal(X, x0) and np.array_equal(Q, q0),
          "IVFIndex changed an array you passed in")
    raises(ValueError, idx.search, Q, 3, 0, msg="nprobe=0 must raise ValueError")
