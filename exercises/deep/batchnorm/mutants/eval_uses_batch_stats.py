import numpy as np


def batchnorm_forward(x, gamma, beta, running_mean, running_var, train=True, momentum=0.1, eps=1e-5):
    """x: (N, D). Returns (out, cache, new_running_mean, new_running_var). Eval: cache is None."""
    if not train:
        x_hat = (x - x.mean(axis=0)) / np.sqrt(x.var(axis=0) + eps)
        return gamma * x_hat + beta, None, running_mean.copy(), running_var.copy()

    mu = x.mean(axis=0)
    var = x.var(axis=0)                     # biased: divides by N
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mu) * inv_std
    out = gamma * x_hat + beta

    new_rm = (1.0 - momentum) * running_mean + momentum * mu
    new_rv = (1.0 - momentum) * running_var + momentum * var
    cache = (x_hat, inv_std, gamma)
    return out, cache, new_rm, new_rv


def batchnorm_backward(dout, cache):
    """Train-mode backward. Returns (dx, dgamma, dbeta)."""
    x_hat, inv_std, gamma = cache
    N = dout.shape[0]
    dbeta = dout.sum(axis=0)
    dgamma = (dout * x_hat).sum(axis=0)
    dx_hat = dout * gamma
    # Paths through x_hat directly, through the mean, and through the variance.
    dx = inv_std / N * (N * dx_hat - dx_hat.sum(axis=0) - x_hat * (dx_hat * x_hat).sum(axis=0))
    return dx, dgamma, dbeta
