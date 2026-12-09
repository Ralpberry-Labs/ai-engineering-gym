import numpy as np


def batchnorm_forward(x, gamma, beta, running_mean, running_var, train=True, momentum=0.1, eps=1e-5):
    """x: (N, D). Returns (out, cache, new_running_mean, new_running_var). Eval: cache is None."""
    raise NotImplementedError


def batchnorm_backward(dout, cache):
    """Train-mode backward. Returns (dx, dgamma, dbeta)."""
    raise NotImplementedError
