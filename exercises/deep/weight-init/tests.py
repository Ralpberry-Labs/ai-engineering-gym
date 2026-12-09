import numpy as np
from aigym.harness import check, close, same_shape


def test_shapes_and_dtype(m):
    """both return float64 arrays of shape (fan_in, fan_out)"""
    for fn in (m.xavier_uniform, m.he_normal):
        W = fn(7, 3, np.random.default_rng(0))
        same_shape(W, (7, 3), what=f"{fn.__name__}(7, 3)")
        check(W.dtype == np.float64, f"{fn.__name__} dtype is {W.dtype}, expected float64")


def test_xavier_bound(m):
    """xavier_uniform stays inside [-a, a] and nearly reaches the bound"""
    W = m.xavier_uniform(300, 200, np.random.default_rng(1))
    a = np.sqrt(6 / 500)
    mx = float(np.abs(W).max())
    check(mx <= a + 1e-12, f"max |W| is {mx:.5f}, but the bound a = sqrt(6/500) = {a:.5f}")
    check(mx > 0.99 * a, f"max |W| is {mx:.5f}; with 60000 draws it should come within 1% of a = {a:.5f}")


def test_xavier_variance(m):
    """xavier_uniform has variance 2 / (fan_in + fan_out), scaled by gain^2"""
    W = m.xavier_uniform(400, 600, np.random.default_rng(2))
    close(W.var(), 2 / 1000, rtol=0.03, what="Var(W) for xavier_uniform(400, 600)")
    close(W.mean(), 0.0, atol=2e-4, what="mean of W")
    W = m.xavier_uniform(400, 600, np.random.default_rng(2), gain=np.sqrt(2))
    close(W.var(), 4 / 1000, rtol=0.03, what="Var(W) with gain = sqrt(2)")


def test_he_std(m):
    """he_normal has std sqrt(2 / fan_in)"""
    W = m.he_normal(512, 512, np.random.default_rng(3))
    close(W.std(), np.sqrt(2 / 512), rtol=0.02, what="std of he_normal(512, 512)")
    close(W.mean(), 0.0, atol=1e-3, what="mean of W")


def test_he_uses_fan_in(m):
    """he_normal scales by fan_in, not fan_out"""
    W = m.he_normal(100, 2000, np.random.default_rng(4))
    s = float(W.std())
    check(abs(s - np.sqrt(2 / 100)) < 0.02 * np.sqrt(2 / 100),
          f"std is {s:.4f}; for fan_in=100 it should be sqrt(2/100) = {np.sqrt(2/100):.4f}"
          + (" (you seem to use fan_out)" if abs(s - np.sqrt(2 / 2000)) < 0.005 else ""))


def test_seeded_rng(m):
    """same seed gives the same weights, a different seed different ones"""
    for fn in (m.xavier_uniform, m.he_normal):
        a = fn(20, 30, np.random.default_rng(42))
        b = fn(20, 30, np.random.default_rng(42))
        c = fn(20, 30, np.random.default_rng(43))
        check(np.array_equal(a, b), f"{fn.__name__}: two calls with default_rng(42) differ; draw only from rng")
        check(not np.array_equal(a, c), f"{fn.__name__}: different seeds gave identical weights")


def test_deep_relu_stack(m):
    """He init keeps the activation scale steady through 20 ReLU layers"""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(256, 256))
    h = x
    for _ in range(20):
        h = np.maximum(h @ m.he_normal(256, 256, rng), 0.0)
    ms = float(np.mean(h ** 2))
    check(0.4 < ms < 2.5,
          f"mean square activation after 20 ReLU layers is {ms:.3g}; with He init it should stay near 1 "
          "(far below 1 means the variance is too small, far above means too large)")
