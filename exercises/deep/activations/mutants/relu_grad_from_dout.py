import numpy as np

_C = np.sqrt(2.0 / np.pi)
_A = 0.044715


def relu_forward(x):
    """max(0, x) elementwise. Must not modify x."""
    return np.maximum(x, 0.0)


def relu_backward(dout, x):
    """dL/dx given dL/dy = dout and the forward input x."""
    return dout * (dout > 0)


def gelu(x):
    """GELU, tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))."""
    return 0.5 * x * (1.0 + np.tanh(_C * (x + _A * x ** 3)))


def gelu_backward(dout, x):
    """dout * d gelu(x) / dx for the tanh approximation."""
    t = np.tanh(_C * (x + _A * x ** 3))
    du = _C * (1.0 + 3.0 * _A * x ** 2)
    # product rule: d/dx [0.5 x] * (1 + t)  +  0.5 x * d/dx [1 + t]
    grad = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * du
    return dout * grad


def sigmoid(x):
    """1 / (1 + exp(-x)), finite for any x."""
    # exp(-|x|) is always in (0, 1], so nothing overflows.
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
