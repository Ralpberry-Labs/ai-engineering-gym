import numpy as np
from aigym.harness import check, close, same_shape, unchanged, gradcheck


def _data(seed, n=80, d=3, noise=0.1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w = rng.normal(size=d)
    y = X @ w + 1.5 + noise * rng.normal(size=n)
    return X, y


def test_tiny_example(m):
    """loss and gradient on y = 2x + 1 at zero weights"""
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([3.0, 5.0, 7.0])
    loss, dw, db = m.mse_loss_and_grad(X, y, np.zeros(1), 0.0)
    close(loss, 83.0 / 3.0, what="loss")
    close(dw, np.array([-68.0 / 3.0]), what="dw")
    close(db, -10.0, what="db")


def test_gradient_matches_numerical(m):
    """dw and db match a numerical gradient"""
    X, y = _data(0, n=12, d=4)
    rng = np.random.default_rng(1)
    w, b = rng.normal(size=4), 0.3
    _, dw, db = m.mse_loss_and_grad(X, y, w, b)
    same_shape(dw, (4,), what="dw")
    gradcheck(lambda v: m.mse_loss_and_grad(X, y, v, b)[0], w, dw, what="dw")
    gradcheck(lambda v: m.mse_loss_and_grad(X, y, w, float(v[0]))[0], np.array([b]),
              np.array([db]), what="db")


def test_one_step(m):
    """a single epoch takes one step from zero weights"""
    X, y = _data(2, n=10, d=2)
    w, b, losses = m.fit_linear_gd(X, y, lr=0.1, epochs=1)
    r = -y
    close(w, -0.1 * (2 / 10) * (X.T @ r), what="w after one step")
    close(b, -0.1 * (2 / 10) * r.sum(), what="b after one step")
    check(len(losses) == 1, f"losses should have 1 entry for epochs=1, got {len(losses)}")
    close(losses[0], np.mean(y ** 2), what="losses[0] (loss at zero weights, before the step)")


def test_loss_history(m):
    """loss history has one entry per epoch, starts at zero-weight loss, and goes down"""
    X, y = _data(3)
    _, _, losses = m.fit_linear_gd(X, y, lr=0.05, epochs=50)
    check(len(losses) == 50, f"expected 50 losses, got {len(losses)}")
    close(losses[0], np.mean(y ** 2), what="losses[0]")
    L = np.array(losses, dtype=float)
    check(np.all(np.diff(L) <= 1e-12), "with a small learning rate the loss must never go up")


def test_closed_form_recovers_weights(m):
    """closed_form recovers the exact weights and bias of noiseless data"""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 3)) + 10.0  # not centred
    w_true = np.array([2.0, -1.0, 0.5])
    y = X @ w_true - 4.0
    w, b = m.closed_form(X, y)
    same_shape(w, (3,), what="w from closed_form")
    close(w, w_true, rtol=1e-6, atol=1e-6, what="w from closed_form")
    close(b, -4.0, rtol=1e-6, atol=1e-6, what="b from closed_form (did you add a ones column?)")


def test_gd_matches_closed_form(m):
    """gradient descent converges to the least-squares answer"""
    X, y = _data(5, n=200, d=3, noise=0.3)
    w, b, losses = m.fit_linear_gd(X, y, lr=0.1, epochs=1000)
    check(np.isfinite(losses[-1]), "training diverged (loss is nan/inf); check the gradient scale")
    w_ref = np.linalg.lstsq(np.hstack([X, np.ones((200, 1))]), y, rcond=None)[0]
    close(w, w_ref[:3], rtol=1e-4, atol=1e-5, what="w after gradient descent")
    close(b, w_ref[3], rtol=1e-4, atol=1e-5, what="b after gradient descent")
    wc, bc = m.closed_form(X, y)
    close(wc, w, rtol=1e-4, atol=1e-5, what="closed_form w vs gradient descent w")
    close(bc, b, rtol=1e-4, atol=1e-5, what="closed_form b vs gradient descent b")


def test_inputs_untouched(m):
    """does not modify X or y"""
    X, y = _data(6, n=20, d=2)
    unchanged(lambda a, c: m.fit_linear_gd(a, c, lr=0.1, epochs=5), X, y)
    unchanged(m.closed_form, X, y)
