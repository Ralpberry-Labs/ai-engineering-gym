import numpy as np
from aigym.harness import check, close, same_shape, unchanged, gradcheck


def _setup(seed, N=4, D=3, H=5):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(N, D)), rng.normal(size=(D, H)),
            rng.normal(size=H), rng.normal(size=(N, H)))


def test_forward_small(m):
    """forward matches a hand-checked example"""
    x = np.array([[1.0, 2.0]])
    W = np.array([[1.0, 0.0, -1.0], [2.0, 1.0, 0.5]])
    b = np.array([0.5, 0.0, 0.0])
    close(m.linear_forward(x, W, b), np.array([[5.5, 2.0, 0.0]]), what="linear_forward")


def test_forward_batch(m):
    """forward on a batch with D != H, bias added to every row"""
    x, W, b, _ = _setup(0, N=6, D=3, H=5)
    y = m.linear_forward(x, W, b)
    same_shape(y, (6, 5), what="y")
    want = np.stack([W.T @ x[i] + b for i in range(6)])
    close(y, want, what="y")


def test_backward_shapes(m):
    """dx, dW, db have the shapes of x, W, b"""
    x, W, b, dout = _setup(1, N=4, D=3, H=5)
    out = m.linear_backward(dout, x, W)
    check(isinstance(out, tuple) and len(out) == 3, "linear_backward must return (dx, dW, db)")
    dx, dW, db = out
    same_shape(dx, x.shape, what="dx")
    same_shape(dW, W.shape, what="dW")
    same_shape(db, b.shape, what="db")


def test_dx_gradcheck(m):
    """dx matches the numerical gradient"""
    x, W, b, dout = _setup(2)
    dx, _, _ = m.linear_backward(dout, x, W)
    gradcheck(lambda xx: np.sum((xx @ W + b) * dout), x, dx, what="dx")


def test_dW_gradcheck(m):
    """dW matches the numerical gradient"""
    x, W, b, dout = _setup(3)
    _, dW, _ = m.linear_backward(dout, x, W)
    gradcheck(lambda WW: np.sum((x @ WW + b) * dout), W, dW, what="dW")


def test_db_gradcheck(m):
    """db sums over the batch and matches the numerical gradient"""
    x, W, b, dout = _setup(4, N=7)
    _, _, db = m.linear_backward(dout, x, W)
    gradcheck(lambda bb: np.sum((x @ W + bb) * dout), b, db, what="db")


def test_single_example(m):
    """works with a batch of one"""
    x, W, b, dout = _setup(5, N=1, D=4, H=2)
    y = m.linear_forward(x, W, b)
    close(y, x @ W + b, what="y for N=1")
    dx, dW, db = m.linear_backward(dout, x, W)
    close(dx, dout @ W.T, what="dx for N=1")
    close(dW, np.outer(x[0], dout[0]), what="dW for N=1")


def test_inputs_untouched(m):
    """does not modify x, W, b or dout"""
    x, W, b, dout = _setup(6)
    unchanged(m.linear_forward, x, W, b)
    unchanged(m.linear_backward, dout, x, W)
