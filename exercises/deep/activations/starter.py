import numpy as np


def relu_forward(x):
    """max(0, x) elementwise. Must not modify x."""
    raise NotImplementedError


def relu_backward(dout, x):
    """dL/dx given dL/dy = dout and the forward input x."""
    raise NotImplementedError


def gelu(x):
    """GELU, tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))."""
    raise NotImplementedError


def gelu_backward(dout, x):
    """dout * d gelu(x) / dx for the tanh approximation."""
    raise NotImplementedError


def sigmoid(x):
    """1 / (1 + exp(-x)), finite for any x."""
    raise NotImplementedError
