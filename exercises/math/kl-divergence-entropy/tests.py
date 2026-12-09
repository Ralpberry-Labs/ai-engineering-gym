import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _dirichlet(rng, shape):
    x = rng.gamma(1.0, size=shape)
    return x / x.sum(axis=-1, keepdims=True)


def _ref_kl(p, q):
    return np.sum(p * (np.log(p) - np.log(q)), axis=-1)


def test_small_example(m):
    """hand-checked values for a small pair of distributions"""
    p = np.array([0.5, 0.5, 0.0])
    q = np.array([0.25, 0.25, 0.5])
    close(m.entropy(p), np.log(2), what="entropy")
    close(m.cross_entropy(p, q), np.log(4), what="cross_entropy")
    close(m.kl_divergence(p, q), np.log(2), what="kl_divergence(p, q)")


def test_zero_log_zero(m):
    """one-hot and sparse p give finite values (0 log 0 = 0)"""
    onehot = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    close(m.entropy(onehot), np.zeros(2), what="entropy of one-hot rows")
    q = np.array([[0.2, 0.7, 0.1], [0.6, 0.3, 0.1]])
    close(m.cross_entropy(onehot, q), -np.log([0.7, 0.6]), what="cross_entropy with one-hot p")
    close(m.kl_divergence(onehot, q), -np.log([0.7, 0.6]), what="kl_divergence with one-hot p")


def test_uniform_entropy(m):
    """the uniform distribution over K outcomes has entropy log K"""
    for K in (2, 5, 1000):
        close(m.entropy(np.full(K, 1.0 / K)), np.log(K), what=f"entropy(uniform over {K})")


def test_kl_random(m):
    """KL matches the formula, is >= 0, and is 0 for identical rows"""
    rng = np.random.default_rng(0)
    p, q = _dirichlet(rng, (6, 5)), _dirichlet(rng, (6, 5))
    kl = m.kl_divergence(p, q)
    same_shape(kl, (6,), what="kl_divergence of (6, 5) inputs")
    close(kl, _ref_kl(p, q), what="kl_divergence")
    check(np.all(kl >= -1e-12), "KL divergence must be >= 0")
    close(m.kl_divergence(p, p), np.zeros(6), atol=1e-12, what="kl_divergence(p, p)")


def test_identity(m):
    """cross_entropy(p, q) == entropy(p) + kl_divergence(p, q)"""
    rng = np.random.default_rng(1)
    p, q = _dirichlet(rng, (4, 7)), _dirichlet(rng, (4, 7))
    close(m.cross_entropy(p, q), -np.sum(p * np.log(q), axis=-1), what="cross_entropy")
    close(m.cross_entropy(p, q), m.entropy(p) + m.kl_divergence(p, q),
          what="H(p) + KL(p || q)")


def test_q_has_zeros(m):
    """q = 0 where p > 0 gives a large finite value, using eps"""
    p = np.array([0.5, 0.5])
    q = np.array([1.0, 0.0])
    want = -0.5 * np.log(1e-12)
    close(m.cross_entropy(p, q), want, rtol=1e-6, what="cross_entropy with q = 0")
    close(m.kl_divergence(p, q), want + 0.5 * np.log(0.5) * 2, rtol=1e-6,
          what="kl_divergence with q = 0")


def test_axis_and_batch(m):
    """reduces the requested axis of a 3-D batch"""
    rng = np.random.default_rng(2)
    p, q = _dirichlet(rng, (2, 3, 4)), _dirichlet(rng, (2, 3, 4))
    pt, qt = np.moveaxis(p, -1, 0), np.moveaxis(q, -1, 0)
    h = m.entropy(pt, axis=0)
    same_shape(h, (2, 3), what="entropy(axis=0) of a (4, 2, 3) array")
    close(h, -np.sum(p * np.log(p), axis=-1), what="entropy(axis=0)")
    close(m.kl_divergence(pt, qt, axis=0), _ref_kl(p, q), what="kl_divergence(axis=0)")


def test_input_untouched(m):
    """does not modify p or q"""
    p = np.array([[0.0, 0.3, 0.7]])
    q = np.array([[0.5, 0.0, 0.5]])
    unchanged(m.kl_divergence, p, q)
    unchanged(m.entropy, p)
