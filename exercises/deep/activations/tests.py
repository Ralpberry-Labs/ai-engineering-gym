import numpy as np
from aigym.harness import check, close, same_shape, unchanged, gradcheck

C = np.sqrt(2.0 / np.pi)


def _ref_gelu(x):
    return 0.5 * x * (1.0 + np.tanh(C * (x + 0.044715 * x ** 3)))


def test_relu_small(m):
    """relu forward and backward on a hand-checked vector"""
    x = np.array([-1.0, 0.0, 2.0, -0.5, 3.0])
    close(m.relu_forward(x), np.array([0.0, 0.0, 2.0, 0.0, 3.0]), what="relu_forward")
    dout = np.array([5.0, 5.0, 5.0, -2.0, -2.0])
    close(m.relu_backward(dout, x), np.array([0.0, 0.0, 5.0, 0.0, -2.0]),
          what="relu_backward (gradient is dout where x > 0, else 0)")


def test_relu_batch_shapes(m):
    """relu keeps the shape of a (B, T, D) batch and backward matches the numerical gradient"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 4))
    x[np.abs(x) < 1e-3] = 0.5  # keep clear of the kink for the numerical check
    dout = rng.normal(size=x.shape)
    y = m.relu_forward(x)
    same_shape(y, x.shape, what="relu_forward(x)")
    dx = m.relu_backward(dout, x)
    same_shape(dx, x.shape, what="relu_backward")
    gradcheck(lambda z: np.sum(np.maximum(z, 0) * dout), x, dx, what="relu dx")


def test_gelu_values(m):
    """gelu matches the tanh-approximation formula"""
    x = np.linspace(-6, 6, 25)
    close(m.gelu(x), _ref_gelu(x), what="gelu")
    close(m.gelu(np.array([-1.0, 0.0, 1.0])),
          np.array([-0.15880801, 0.0, 0.84119199]), rtol=1e-6, what="gelu([-1, 0, 1])")


def test_gelu_backward_gradcheck(m):
    """gelu_backward matches the numerical gradient"""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 5)) * 2
    dout = rng.normal(size=x.shape)
    dx = m.gelu_backward(dout, x)
    same_shape(dx, x.shape, what="gelu_backward")
    gradcheck(lambda z: np.sum(_ref_gelu(z) * dout), x, dx, what="gelu dx")


def test_sigmoid_values(m):
    """sigmoid matches 1 / (1 + exp(-x)) on ordinary inputs"""
    x = np.linspace(-20, 20, 41).reshape(41, 1)
    s = m.sigmoid(x)
    same_shape(s, x.shape, what="sigmoid(x)")
    close(s, 1.0 / (1.0 + np.exp(-x)), what="sigmoid")


def test_sigmoid_extremes(m):
    """sigmoid stays finite and saturates correctly at +-1000"""
    x = np.array([-1000.0, -745.0, -50.0, 0.0, 50.0, 745.0, 1000.0])
    s = m.sigmoid(x)
    check(np.all(np.isfinite(s)), f"sigmoid produced nan/inf: {s}")
    close(s, np.array([0.0, 0.0, 1.9287498479639178e-22, 0.5, 1.0, 1.0, 1.0]),
          rtol=1e-6, atol=1e-300, what="sigmoid at extremes")


def test_inputs_untouched(m):
    """no function modifies its inputs"""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3, 4))
    dout = rng.normal(size=(3, 4))
    unchanged(m.relu_forward, x)
    unchanged(m.relu_backward, dout, x)
    unchanged(m.gelu, x)
    unchanged(m.gelu_backward, dout, x)
    unchanged(m.sigmoid, x)
