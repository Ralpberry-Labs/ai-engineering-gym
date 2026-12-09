import numpy as np
from aigym.harness import check, close, same_shape


def test_trace_small(m):
    """batched trace on a hand-checked example"""
    a = np.arange(8.0).reshape(2, 2, 2)
    close(m.batched_trace(a), np.array([3.0, 11.0]), what="batched_trace")


def test_trace_random(m):
    """batched trace matches a loop"""
    a = np.random.default_rng(0).normal(size=(4, 5, 5))
    want = np.array([sum(a[b, i, i] for i in range(5)) for b in range(4)])
    close(m.batched_trace(a), want, what="batched_trace")


def test_matmul(m):
    """batched matmul matches a per-item loop"""
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(3, 2, 4)), rng.normal(size=(3, 4, 5))
    out = m.batched_matmul(a, b)
    same_shape(out, (3, 2, 5), what="batched_matmul((3,2,4), (3,4,5))")
    close(out, np.stack([a[i] @ b[i] for i in range(3)]), what="batched_matmul")


def test_outer(m):
    """batched outer product has shape (B, n, m)"""
    rng = np.random.default_rng(2)
    u, v = rng.normal(size=(3, 2)), rng.normal(size=(3, 4))
    out = m.batched_outer(u, v)
    same_shape(out, (3, 2, 4), what="batched_outer((3,2), (3,4))")
    close(out, np.stack([np.outer(u[i], v[i]) for i in range(3)]), what="batched_outer")


def test_bilinear(m):
    """bilinear form gives one number per batch item"""
    rng = np.random.default_rng(3)
    x, W, y = rng.normal(size=(5, 3)), rng.normal(size=(3, 4)), rng.normal(size=(5, 4))
    out = m.bilinear(x, W, y)
    same_shape(out, (5,), what="bilinear(x(5,3), W(3,4), y(5,4))")
    close(out, np.array([x[i] @ W @ y[i] for i in range(5)]), what="bilinear")


def test_attention_square(m):
    """attention scores for self-attention (T == S)"""
    rng = np.random.default_rng(4)
    q, k = rng.normal(size=(2, 3, 4, 8)), rng.normal(size=(2, 3, 4, 8))
    close(m.attention_scores(q, k), q @ np.swapaxes(k, -1, -2), what="attention_scores")


def test_attention_cross(m):
    """attention scores when queries and keys have different lengths"""
    rng = np.random.default_rng(5)
    q, k = rng.normal(size=(2, 3, 1, 8)), rng.normal(size=(2, 3, 6, 8))
    s = m.attention_scores(q, k)
    same_shape(s, (2, 3, 1, 6), what="attention_scores(q(2,3,1,8), k(2,3,6,8))")
    want = np.zeros((2, 3, 1, 6))
    for b, h, t, j in np.ndindex(2, 3, 1, 6):
        want[b, h, t, j] = q[b, h, t] @ k[b, h, j]
    close(s, want, what="attention_scores")
