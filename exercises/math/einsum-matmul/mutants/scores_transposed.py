import numpy as np


def batched_matmul(a, b):
    """a: (B, n, k), b: (B, k, m) -> (B, n, m)."""
    return np.einsum("bnk,bkm->bnm", a, b)


def batched_outer(u, v):
    """u: (B, n), v: (B, m) -> (B, n, m) with out[b, i, j] = u[b, i] * v[b, j]."""
    return np.einsum("bi,bj->bij", u, v)


def bilinear(x, W, y):
    """x: (B, n), W: (n, m), y: (B, m) -> (B,) with out[b] = x[b] @ W @ y[b]."""
    return np.einsum("bi,ij,bj->b", x, W, y)


def batched_trace(a):
    """a: (B, n, n) -> (B,) sum of each matrix's diagonal."""
    return np.einsum("bii->b", a)


def attention_scores(q, k):
    """q: (B, H, T, D), k: (B, H, S, D) -> (B, H, T, S) with out = q . k over D."""
    return np.einsum("bhtd,bhsd->bhst", q, k)
