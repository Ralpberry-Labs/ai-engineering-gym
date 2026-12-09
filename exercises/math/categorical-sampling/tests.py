import numpy as np
from aigym.harness import check, close, same_shape


def _softmax(x):
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _as_ints(x, what):
    x = np.asarray(x)
    check(np.issubdtype(x.dtype, np.integer), f"{what}: dtype is {x.dtype}; return integer indices")
    return x


def test_inverse_cdf_small(m):
    """inverse CDF picks the interval each u lands in"""
    p = np.tile([0.2, 0.5, 0.3], (6, 1))
    u = np.array([0.0, 0.1, 0.25, 0.65, 0.75, 0.999])
    got = _as_ints(m.sample_inverse_cdf(p, u), "sample_inverse_cdf")
    check(np.array_equal(got, [0, 0, 1, 1, 2, 2]), f"got {got.tolist()}, want [0, 0, 1, 1, 2, 2]")


def test_unnormalized_weights(m):
    """weights that do not sum to 1 are scaled by their total"""
    w = np.tile([2.0, 5.0, 3.0], (5, 1))
    u = np.array([0.1, 0.25, 0.65, 0.75, 0.95])
    got = _as_ints(m.sample_inverse_cdf(w, u), "sample_inverse_cdf")
    check(np.array_equal(got, [0, 1, 1, 2, 2]),
          f"got {got.tolist()}, want [0, 1, 1, 2, 2]; scale u by each row's total weight")


def test_zero_weight_never_chosen(m):
    """a category with weight 0 is never returned, even at interval edges"""
    p = np.tile([0.0, 0.5, 0.0, 0.5, 0.0], (5, 1))
    u = np.array([0.0, 0.25, 0.4999, 0.5, 0.9999999])
    got = _as_ints(m.sample_inverse_cdf(p, u), "sample_inverse_cdf")
    check(np.array_equal(got, [1, 1, 1, 3, 3]),
          f"got {got.tolist()}, want [1, 1, 1, 3, 3]; pick the smallest k with cdf[k] > u (strictly)")


def test_inverse_cdf_frequencies(m):
    """evenly spaced u reproduce the probabilities, with batch dims"""
    p = np.array([0.1, 0.4, 0.15, 0.35])
    n = 4000
    u = (np.arange(n) + 0.5) / n
    probs = np.broadcast_to(p, (2, n, 4))
    got = _as_ints(m.sample_inverse_cdf(probs, np.stack([u, u[::-1]])), "sample_inverse_cdf")
    same_shape(got, (2, n), what="samples for probs (2, n, 4)")
    freq = np.stack([np.bincount(np.asarray(row, dtype=np.intp), minlength=4) / n for row in got])
    close(freq, np.stack([p, p]), atol=1e-3, rtol=0, what="sample frequencies")


def test_gumbel_noise(m):
    """gumbel_from_uniform computes -log(-log(u))"""
    g = np.array([-1.0, 0.0, 0.5, 3.0])
    u = np.exp(-np.exp(-g))
    close(m.gumbel_from_uniform(u), g, what="gumbel_from_uniform")


def test_gumbel_max_small(m):
    """Gumbel-max returns argmax(logits + g) and never a masked entry"""
    logits = np.array([[0.0, 2.0, -np.inf], [0.0, 2.0, -np.inf], [1.0, 1.0, 1.0]])
    g = np.array([[1.5, 0.0, 9.0], [2.5, 0.0, 9.0], [0.0, 0.0, 0.1]])
    got = _as_ints(m.sample_gumbel_max(logits, g), "sample_gumbel_max")
    check(np.array_equal(got, [1, 0, 2]), f"got {got.tolist()}, want [1, 0, 2]")


def test_gumbel_max_distribution(m):
    """Gumbel-max samples follow softmax(logits)"""
    rng = np.random.default_rng(0)
    logits = np.array([1.0, -0.5, 2.0, 0.0, -np.inf])
    n = 20000
    u = rng.uniform(1e-12, 1.0, size=(n, 5))
    g = m.gumbel_from_uniform(u)
    got = _as_ints(m.sample_gumbel_max(np.broadcast_to(logits, (n, 5)), g), "sample_gumbel_max")
    freq = np.bincount(np.asarray(got, dtype=np.intp), minlength=5) / n
    close(freq, _softmax(logits), atol=0.015, rtol=0, what="Gumbel-max sample frequencies")
