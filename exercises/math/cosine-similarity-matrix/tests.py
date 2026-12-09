import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _ref_cos(a, b):
    out = np.zeros(a.shape[:-1] + (b.shape[-2],))
    for idx in np.ndindex(*a.shape[:-1]):
        for j in range(b.shape[-2]):
            u = a[idx]
            v = b[idx[:-1] + (j,)]
            nu, nv = np.sqrt(u @ u), np.sqrt(v @ v)
            out[idx + (j,)] = 0.0 if nu == 0 or nv == 0 else (u @ v) / (nu * nv)
    return out


def test_normalize_small(m):
    """normalize gives unit vectors on a small example"""
    close(m.normalize(np.array([[3.0, 4.0], [1.0, 0.0]])),
          np.array([[0.6, 0.8], [1.0, 0.0]]), what="normalize")


def test_normalize_axis(m):
    """normalize respects the axis argument"""
    x = np.random.default_rng(0).normal(size=(4, 3, 5))
    for ax in (0, 1, -1):
        y = m.normalize(x, axis=ax)
        same_shape(y, x.shape, what=f"normalize(axis={ax})")
        close(np.sqrt((y ** 2).sum(axis=ax)), np.ones(np.delete(x.shape, ax % 3)),
              what=f"L2 norms after normalize(axis={ax})")


def test_cosine_small(m):
    """cosine similarity on a hand-checked example"""
    a = np.array([[1.0, 0.0], [1.0, 1.0]])
    b = np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, 0.0]])
    r = 1 / np.sqrt(2)
    close(m.cosine_similarity(a, b), np.array([[1.0, 0.0, -1.0], [r, r, -r]]),
          what="cosine_similarity")


def test_cosine_random(m):
    """matches a loop reference for n != m, and lies in [-1, 1]"""
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(5, 8)) * 3, rng.normal(size=(7, 8))
    s = m.cosine_similarity(a, b)
    same_shape(s, (5, 7), what="cosine_similarity(a(5,8), b(7,8))")
    close(s, _ref_cos(a, b), what="cosine_similarity")
    check(np.all(np.abs(s) <= 1 + 1e-9), "cosine similarities must lie in [-1, 1]")


def test_scale_invariant(m):
    """scaling a vector does not change its similarities; self-similarity is 1"""
    rng = np.random.default_rng(2)
    a = rng.normal(size=(4, 6))
    s = m.cosine_similarity(a, a)
    close(np.diag(s), np.ones(4), what="diagonal of cosine_similarity(a, a)")
    close(m.cosine_similarity(a * 1e3, a * 1e-3), s, what="similarities after rescaling")


def test_zero_vectors(m):
    """zero vectors give similarity 0, never nan"""
    a = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]])
    b = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    close(m.cosine_similarity(a, b), np.array([[0.0, 0.0], [0.0, 1.0 / 3.0]]),
          what="cosine_similarity with zero vectors")
    close(m.normalize(np.zeros((2, 3))), np.zeros((2, 3)), what="normalize(zeros)")


def test_batched(m):
    """leading batch dims are kept and not mixed"""
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(2, 3, 4, 5)), rng.normal(size=(2, 3, 6, 5))
    s = m.cosine_similarity(a, b)
    same_shape(s, (2, 3, 4, 6), what="cosine_similarity(a(2,3,4,5), b(2,3,6,5))")
    close(s, _ref_cos(a, b), what="batched cosine_similarity")


def test_input_untouched(m):
    """does not modify the caller's arrays"""
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(2, 4))
    unchanged(m.cosine_similarity, a, b)
    unchanged(m.normalize, a)
