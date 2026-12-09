import numpy as np
from aigym.harness import check, unchanged

Q = np.array([1.0, 0.6])
DOCS = np.array([[1.0, 0.10], [1.0, 0.12], [0.1, 1.00]])


def _unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x, dtype=float), where=n > 0)


def _ref(q, D, k, lam):
    X, qq = _unit(D), _unit(q)
    rel = X @ qq
    S = X @ X.T
    picked = []
    for _ in range(min(k, len(X))):
        best, bi = -np.inf, -1
        for i in range(len(X)):
            if i in picked:
                continue
            s = rel[i] if not picked else lam * rel[i] - (1 - lam) * max(S[i, j] for j in picked)
            if s > best:
                best, bi = s, i
        picked.append(bi)
    return picked


def _ids(got):
    return [int(i) for i in got]


def test_small_example(m):
    """drops the near-duplicate on the 3-document example"""
    got = _ids(m.mmr(Q, DOCS, 3, lambda_=0.5))
    check(got == [1, 2, 0], f"got {got}, want [1, 2, 0]")


def test_lambda_one_is_relevance(m):
    """lambda_=1 returns plain top-k by cosine"""
    rng = np.random.default_rng(0)
    q, D = rng.normal(size=12), rng.normal(size=(40, 12)) * rng.uniform(0.5, 4, size=(40, 1))
    rel = _unit(D) @ _unit(q)
    want = list(np.argsort(-rel, kind="stable")[:8])
    got = _ids(m.mmr(q, D, 8, lambda_=1.0))
    check(got == want, f"lambda_=1 should rank by relevance only\n  got  {got}\n  want {want}")


def test_random_matches_reference(m):
    """random embeddings match a step-by-step reference for several lambdas"""
    rng = np.random.default_rng(1)
    base = rng.normal(size=(15, 16))
    D = np.vstack([base, base[:10] + 0.05 * rng.normal(size=(10, 16))])  # include near-duplicates
    q = base[0] + 0.5 * rng.normal(size=16)
    for lam in (0.3, 0.5, 0.7, 0.9):
        got = _ids(m.mmr(q, D, 10, lambda_=lam))
        want = _ref(q, D, 10, lam)
        check(got == want, f"lambda_={lam}:\n  got  {got}\n  want {want}")


def test_exact_duplicates(m):
    """an exact duplicate of the first pick is not picked second"""
    D = np.array([[1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    got = _ids(m.mmr(np.array([1.0, 0.2]), D, 2, lambda_=0.5))
    check(got == [0, 3], f"got {got}, want [0, 3]: row 1 is a copy of row 0, so it adds nothing")


def test_distinct_and_bounded(m):
    """returns min(k, N) distinct indices; k=0 returns []"""
    rng = np.random.default_rng(2)
    D = rng.normal(size=(6, 4))
    got = _ids(m.mmr(rng.normal(size=4), D, 20, lambda_=0.6))
    check(len(got) == 6, f"k=20 with N=6 returned {len(got)} indices, want 6")
    check(sorted(got) == list(range(6)), f"indices must be distinct rows; got {got}")
    check(_ids(m.mmr(D[0], D, 0)) == [], "k=0 must return []")


def test_zero_vectors(m):
    """zero-vector docs have similarity 0 and never cause nan"""
    D = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    got = _ids(m.mmr(np.array([1.0, 0.0]), D, 4, lambda_=0.5))
    check(got == _ref(np.array([1.0, 0.0]), D, 4, 0.5), f"got {got}, want {_ref(np.array([1.0, 0.0]), D, 4, 0.5)}")


def test_scale_invariant(m):
    """scaling a document does not change the selection"""
    D = DOCS.copy()
    D[2] *= 50.0
    got = _ids(m.mmr(Q, D, 3, lambda_=0.5))
    check(got == [1, 2, 0], f"after scaling row 2 by 50 got {got}, want [1, 2, 0]; use cosine, not dot products")


def test_inputs_untouched(m):
    """does not modify query or docs"""
    rng = np.random.default_rng(3)
    unchanged(lambda a, b: m.mmr(a, b, 3), rng.normal(size=5), rng.normal(size=(8, 5)))
