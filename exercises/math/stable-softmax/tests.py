import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _ref_softmax(x, axis):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def test_small_vector(m):
    """matches the textbook formula on a small vector"""
    x = np.array([1.0, 2.0, 3.0])
    close(m.softmax(x), np.exp(x) / np.exp(x).sum(), what="softmax([1,2,3])")


def test_sums_to_one(m):
    """each row is a probability distribution"""
    x = np.random.default_rng(0).normal(size=(5, 7))
    p = m.softmax(x)
    same_shape(p, x.shape)
    check(np.all(p >= 0) and np.all(p <= 1), "softmax values must lie in [0, 1]")
    close(p.sum(axis=-1), np.ones(5), what="row sums")


def test_huge_logits(m):
    """no overflow for logits around 1000"""
    x = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, 0.0, 1000.0]])
    close(m.softmax(x), _ref_softmax(x, -1), what="softmax of huge logits")


def test_any_axis(m):
    """works along axis 0, axis 1 and negative axes"""
    x = np.random.default_rng(1).normal(size=(3, 4, 5)) * 5
    for ax in (0, 1, -1, -2):
        close(m.softmax(x, axis=ax), _ref_softmax(x, ax), what=f"softmax(axis={ax})")


def test_log_softmax_matches(m):
    """log_softmax equals log(softmax) where both are finite"""
    x = np.random.default_rng(2).normal(size=(4, 6)) * 3
    close(m.log_softmax(x), np.log(_ref_softmax(x, -1)), what="log_softmax")
    close(m.log_softmax(x, axis=0), np.log(_ref_softmax(x, 0)), what="log_softmax(axis=0)")


def test_log_softmax_stays_finite(m):
    """log_softmax gives -1000, not -inf, for a vanishing probability"""
    x = np.array([0.0, -1000.0])
    close(m.log_softmax(x), np.array([0.0, -1000.0]), what="log_softmax([0, -1000])")


def test_input_untouched(m):
    """does not modify the caller's array"""
    x = np.random.default_rng(3).normal(size=(2, 3))
    unchanged(m.softmax, x)
    unchanged(m.log_softmax, x)
