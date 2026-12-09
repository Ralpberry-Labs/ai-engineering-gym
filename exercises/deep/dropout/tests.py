import numpy as np
from aigym.harness import check, close, same_shape, raises, unchanged


def test_eval_is_identity(m):
    """eval mode returns x unchanged and no mask"""
    x = np.random.default_rng(0).normal(size=(3, 5))
    out, mask = m.dropout_forward(x, 0.4, np.random.default_rng(1), train=False)
    close(out, x, what="eval-mode output")
    check(mask is None, f"eval-mode mask should be None, got {type(mask).__name__}")
    dout = np.ones((3, 5))
    close(m.dropout_backward(dout, None), dout, what="backward with mask=None")


def test_p_zero_keeps_all(m):
    """p = 0 keeps every unit"""
    x = np.random.default_rng(2).normal(size=(4, 6))
    out, mask = m.dropout_forward(x, 0.0, np.random.default_rng(3))
    close(out, x, what="output with p=0")
    close(mask, np.ones_like(x), what="mask with p=0")


def test_kept_units_are_scaled(m):
    """kept units are divided by 1 - p, dropped units are 0"""
    x = np.random.default_rng(4).normal(size=(50, 40))
    p = 0.25
    out, mask = m.dropout_forward(x, p, np.random.default_rng(5))
    same_shape(out, x.shape, what="out")
    same_shape(mask, x.shape, what="mask")
    vals = set(np.unique(np.round(mask, 12)).tolist())
    check(vals <= {0.0, round(1 / (1 - p), 12)},
          f"mask entries must be 0 or 1/(1-p) = {1/(1-p):.4f}; found {sorted(vals)[:5]}")
    close(out, x * mask, what="out (should equal x * mask)")


def test_drop_rate(m):
    """about a fraction p of units is dropped"""
    x = np.ones((200, 500))
    out, _ = m.dropout_forward(x, 0.3, np.random.default_rng(6))
    frac = float(np.mean(out == 0))
    check(abs(frac - 0.3) < 0.01, f"dropped fraction is {frac:.3f}, expected about p = 0.3")


def test_mean_preserved_high_p(m):
    """the average activation is unchanged, even for p = 0.95"""
    x = np.full((400, 500), 2.0)
    out, _ = m.dropout_forward(x, 0.95, np.random.default_rng(7))
    check(np.all(np.isfinite(out)), "output has nan/inf for p = 0.95")
    mu = float(out.mean())
    check(abs(mu - 2.0) < 0.1, f"mean output is {mu:.3f}; inverted dropout should keep it near the input mean 2.0")


def test_backward(m):
    """backward routes the gradient through the same mask, scale included"""
    rng = np.random.default_rng(8)
    x = rng.normal(size=(6, 7))
    p = 0.4
    out, mask = m.dropout_forward(x, p, np.random.default_rng(9))
    dout = rng.normal(size=x.shape)
    dx = m.dropout_backward(dout, mask)
    kept = out != 0
    close(dx[~kept], np.zeros(int((~kept).sum())), what="gradient at dropped units")
    close(dx[kept], dout[kept] / (1 - p), what="gradient at kept units (dout / (1 - p))")


def test_invalid_p(m):
    """p = 1 and negative p raise ValueError"""
    x = np.ones(3)
    raises(ValueError, m.dropout_forward, x, 1.0, np.random.default_rng(0),
           msg="p = 1.0 must raise ValueError (everything dropped, scale 1/0)")
    raises(ValueError, m.dropout_forward, x, -0.1, np.random.default_rng(0),
           msg="p = -0.1 must raise ValueError")


def test_seeded_and_pure(m):
    """same seed gives the same mask, and x is not modified"""
    x = np.random.default_rng(10).normal(size=(8, 8))
    a, ma = unchanged(lambda xx: m.dropout_forward(xx, 0.5, np.random.default_rng(11)), x, what="x")
    b, mb = m.dropout_forward(x, 0.5, np.random.default_rng(11))
    check(np.array_equal(ma, mb), "two calls with default_rng(11) gave different masks; draw only from rng")
