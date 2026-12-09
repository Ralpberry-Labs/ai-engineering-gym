import numpy as np


def layernorm_forward(x, gamma, beta, eps=1e-5):
    """Normalize over the last axis of x (..., D). Returns (out, cache)."""
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    rstd = 1.0 / (np.sqrt(var) + eps)
    x_hat = (x - mu) * rstd
    return gamma * x_hat + beta, (x_hat, rstd, gamma)


def layernorm_backward(dout, cache):
    """Returns (dx, dgamma, dbeta); dgamma/dbeta sum over all leading axes."""
    x_hat, rstd, gamma = cache
    D = dout.shape[-1]
    lead = tuple(range(dout.ndim - 1))
    dgamma = (dout * x_hat).sum(axis=lead)
    dbeta = dout.sum(axis=lead)
    g = dout * gamma
    dx = rstd * (g - g.mean(axis=-1, keepdims=True)
                 - x_hat * (g * x_hat).mean(axis=-1, keepdims=True))
    return dx, dgamma.reshape(D), dbeta.reshape(D)
