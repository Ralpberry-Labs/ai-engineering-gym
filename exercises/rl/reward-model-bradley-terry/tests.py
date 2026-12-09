import numpy as np
from aigym.harness import check, close, same_shape, unchanged, gradcheck


def _nll(x):
    return np.mean(np.logaddexp(0.0, -x))


def test_small_example(m):
    """equal scores and a gap of 2, by hand"""
    loss, dc, dr, acc = m.bradley_terry_loss(np.array([0.0, 2.0]), np.array([0.0, 0.0]))
    check(isinstance(loss, float), f"loss must be a Python float, got {type(loss).__name__}")
    close(loss, (np.log(2.0) + np.log1p(np.exp(-2.0))) / 2, what="loss")
    close(dc, np.array([-0.25, -0.5 / (1 + np.exp(2.0))]), what="d_chosen")
    close(dr, -dc, what="d_rejected (should be -d_chosen)")


def test_random_batch(m):
    """loss matches the reference on a random batch"""
    rng = np.random.default_rng(0)
    rc, rr = rng.normal(size=32) * 3, rng.normal(size=32) * 3
    loss, dc, dr, _ = m.bradley_terry_loss(rc, rr)
    close(loss, _nll(rc - rr), what="loss")
    same_shape(dc, (32,), what="d_chosen")
    same_shape(dr, (32,), what="d_rejected")


def test_gradients(m):
    """d_chosen and d_rejected match the numerical gradient"""
    rng = np.random.default_rng(1)
    rc, rr = rng.normal(size=6) * 2, rng.normal(size=6) * 2
    _, dc, dr, _ = m.bradley_terry_loss(rc, rr)
    gradcheck(lambda x: _nll(x - rr), rc, dc, what="d_chosen")
    gradcheck(lambda x: _nll(rc - x), rr, dr, what="d_rejected")


def test_huge_gaps(m):
    """stays finite when the model is very sure, right or wrong"""
    rc = np.array([1000.0, -1000.0, 500.0])
    rr = np.array([0.0, 0.0, -500.0])
    loss, dc, dr, acc = m.bradley_terry_loss(rc, rr)
    close(loss, 1000.0 / 3, what="loss (only the wrong pair costs, 1000 / 3)")
    close(dc, np.array([0.0, -1.0 / 3, 0.0]), what="d_chosen with huge gaps")
    check(np.all(np.isfinite(dr)), "d_rejected has nan/inf")


def test_accuracy_ties(m):
    """accuracy is strict: ties do not count as correct"""
    *_, acc = m.bradley_terry_loss(np.array([1.0, 1.0, 3.0, 0.0]), np.array([1.0, 0.0, 2.0, 5.0]))
    close(acc, 0.5, what="accuracy for pairs (tie, win, win, loss)")
    *_, acc = m.bradley_terry_loss(np.zeros(4), np.zeros(4))
    close(acc, 0.0, what="accuracy when every score is equal")


def test_margin(m):
    """a margin demands a larger gap"""
    rc, rr = np.array([1.0, 3.0]), np.array([0.0, 0.0])
    marg = np.array([1.0, 0.5])
    loss, dc, _, _ = m.bradley_terry_loss(rc, rr, margin=marg)
    close(loss, _nll(rc - rr - marg), what="loss with margin")
    gradcheck(lambda x: _nll(x - rr - marg), rc, dc, what="d_chosen with margin")


def test_inputs_untouched(m):
    """does not modify the score arrays"""
    rng = np.random.default_rng(2)
    unchanged(m.bradley_terry_loss, rng.normal(size=5), rng.normal(size=5))
