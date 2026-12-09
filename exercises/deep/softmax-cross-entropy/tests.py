import numpy as np
from aigym.harness import check, close, same_shape, unchanged, gradcheck


def _ref_loss(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -lp[np.arange(len(y)), y].mean()


def _call(m, logits, y):
    out = m.softmax_cross_entropy(logits, y)
    check(isinstance(out, tuple) and len(out) == 2,
          "softmax_cross_entropy must return (loss, dlogits)")
    loss, d = out
    check(np.ndim(loss) == 0, f"loss must be a scalar, got shape {np.shape(loss)}")
    return float(loss), d


def test_small_example(m):
    """loss and gradient match a hand-checked example"""
    logits = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.0]])
    y = np.array([0, 1])
    loss, d = _call(m, logits, y)
    close(loss, 0.3068820, rtol=1e-6, what="loss")
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    p[[0, 1], [0, 1]] -= 1
    close(d, p / 2, what="dlogits")


def test_uniform_logits(m):
    """equal logits give loss log(C) whatever the labels"""
    logits = np.zeros((5, 10))
    y = np.array([0, 3, 9, 3, 1])
    loss, _ = _call(m, logits, y)
    close(loss, np.log(10.0), what="loss for all-zero logits (should be log C)")


def test_loss_is_batch_mean(m):
    """loss is the mean over the batch, not the sum"""
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(8, 6))
    y = rng.integers(0, 6, size=8)
    loss, _ = _call(m, logits, y)
    close(loss, _ref_loss(logits, y), what="loss on a random batch of 8")
    loss2, _ = _call(m, np.concatenate([logits, logits]), np.concatenate([y, y]))
    close(loss2, loss, what="loss of the same batch repeated twice (a mean does not change)")


def test_huge_logits(m):
    """stays finite for logits around 1000"""
    logits = np.array([[1000.0, 0.0, -1000.0], [-1000.0, 999.0, 1000.0]])
    y = np.array([0, 1])
    loss, d = _call(m, logits, y)
    close(loss, _ref_loss(logits, y), what="loss with huge logits")
    check(np.all(np.isfinite(d)), "dlogits has nan/inf for huge logits")


def test_gradient_gradcheck(m):
    """dlogits matches the numerical gradient of the mean loss"""
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(5, 4)) * 2
    y = np.array([0, 3, 3, 1, 2])
    _, d = _call(m, logits, y)
    same_shape(d, logits.shape, what="dlogits")
    gradcheck(lambda z: _ref_loss(z, y), logits, d, what="dlogits")


def test_rows_sum_to_zero(m):
    """each gradient row sums to 0 and only the label entry is negative"""
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(6, 5))
    y = np.array([4, 4, 0, 2, 1, 4])
    _, d = _call(m, logits, y)
    close(d.sum(axis=1), np.zeros(6), atol=1e-12, what="row sums of dlogits")
    neg = d < 0
    want = np.zeros_like(neg)
    want[np.arange(6), y] = True
    check(np.array_equal(neg, want),
          "exactly one negative entry per row, at the label; got negatives at "
          f"{[list(np.flatnonzero(r)) for r in neg]}, labels {list(y)}")


def test_inputs_untouched(m):
    """does not modify logits or labels"""
    rng = np.random.default_rng(3)
    logits = rng.normal(size=(4, 3))
    y = np.array([2, 0, 1, 1])
    unchanged(m.softmax_cross_entropy, logits, y)
