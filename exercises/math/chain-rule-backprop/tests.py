import numpy as np
from aigym.harness import check, close, same_shape, unchanged, gradcheck


def _loss(x, W, b):
    return float(np.mean(np.tanh(x @ W + b) ** 2))


def _data(seed, N=4, D=3, H=5):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(N, D)), rng.normal(size=(D, H)) * 0.7, rng.normal(size=H) * 0.3


def test_small_example(m):
    """loss and gradients on a hand-checked 1x2 example"""
    x, W, b = np.array([[1.0, 0.0]]), np.array([[0.5], [2.0]]), np.array([0.0])
    loss, cache = m.forward(x, W, b)
    a = np.tanh(0.5)
    close(loss, a ** 2, what="loss")
    dx, dW, db = m.backward(cache)
    g = 2 * a * (1 - a ** 2)
    close(db, np.array([g]), what="db")
    close(dW, np.array([[g], [0.0]]), what="dW")
    close(dx, np.array([[0.5 * g, 2.0 * g]]), what="dx")


def test_loss_is_mean_over_all(m):
    """the loss averages over all N * H entries"""
    x, W, b = _data(0)
    loss, _ = m.forward(x, W, b)
    close(loss, _loss(x, W, b), what="loss")


def test_shapes(m):
    """gradients have the shapes of x, W and b"""
    x, W, b = _data(1, N=6, D=2, H=3)
    dx, dW, db = m.backward(m.forward(x, W, b)[1])
    same_shape(dx, x.shape, what="dx")
    same_shape(dW, W.shape, what="dW")
    same_shape(db, b.shape, what="db")


def test_grad_W(m):
    """dW matches the numerical gradient"""
    x, W, b = _data(2)
    _, dW, _ = m.backward(m.forward(x, W, b)[1])
    gradcheck(lambda W_: _loss(x, W_, b), W, dW, what="dW")


def test_grad_b(m):
    """db matches the numerical gradient (sum over the batch)"""
    x, W, b = _data(3, N=7)
    _, _, db = m.backward(m.forward(x, W, b)[1])
    gradcheck(lambda b_: _loss(x, W, b_), b, db, what="db")


def test_grad_x(m):
    """dx matches the numerical gradient"""
    x, W, b = _data(4, N=3, D=4, H=2)
    dx, _, _ = m.backward(m.forward(x, W, b)[1])
    gradcheck(lambda x_: _loss(x_, W, b), x, dx, what="dx")


def test_saturated_units(m):
    """gradients stay correct when tanh saturates"""
    x, W, b = _data(5)
    W = W * 6.0
    dx, dW, db = m.backward(m.forward(x, W, b)[1])
    gradcheck(lambda W_: _loss(x, W_, b), W, dW, what="dW with large weights")
    gradcheck(lambda x_: _loss(x_, W, b), x, dx, what="dx with large weights")


def test_input_untouched(m):
    """forward and backward do not modify x, W or b"""
    x, W, b = _data(6)
    x0, W0, b0 = x.copy(), W.copy(), b.copy()
    m.backward(m.forward(x, W, b)[1])
    check(np.array_equal(x, x0) and np.array_equal(W, W0) and np.array_equal(b, b0),
          "x, W or b was changed in place; work on copies")
