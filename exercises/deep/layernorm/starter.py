import numpy as np


def layernorm_forward(x, gamma, beta, eps=1e-5):
    """Normalize over the last axis of x (..., D). Returns (out, cache)."""
    raise NotImplementedError


def layernorm_backward(dout, cache):
    """Returns (dx, dgamma, dbeta); dgamma/dbeta sum over all leading axes."""
    raise NotImplementedError
