import numpy as np
from aigym.harness import check, close, same_shape, unchanged, gradcheck

EPS = 1e-5


def _ref(x, gamma, beta):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + EPS) + beta


def _params(seed, D):
    rng = np.random.default_rng(seed)
    return rng.normal(size=D), rng.normal(size=D)


def _fwd(m, x, gamma, beta):
    out = m.layernorm_forward(x, gamma, beta)
    check(isinstance(out, tuple) and len(out) == 2, "layernorm_forward must return (out, cache)")
    return out


def test_small_example(m):
    """normalizes each row of a small matrix"""
    x = np.array([[1.0, 2.0, 3.0, 4.0], [-2.0, 0.0, 0.0, 6.0]])
    out, _ = _fwd(m, x, np.ones(4), np.zeros(4))
    close(out, _ref(x, np.ones(4), np.zeros(4)), what="layernorm of a 2x4 matrix")


def test_each_vector_normalized(m):
    """every vector along the last axis of (B, T, D) has mean 0 and variance 1"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 5, 8)) * 4 + rng.normal(size=(3, 5, 1)) * 10
    out, _ = _fwd(m, x, np.ones(8), np.zeros(8))
    same_shape(out, x.shape, what="out")
    close(out.mean(-1), np.zeros((3, 5)), atol=1e-10, what="mean over the last axis")
    close(out.var(-1), np.ones((3, 5)), rtol=1e-4, what="variance over the last axis")


def test_gamma_beta_and_1d(m):
    """applies gamma and beta, and accepts a single 1-D vector"""
    gamma, beta = _params(1, 6)
    x = np.random.default_rng(2).normal(size=(4, 6)) * 3
    out, _ = _fwd(m, x, gamma, beta)
    close(out, _ref(x, gamma, beta), what="out = gamma * x_hat + beta")
    out1, _ = _fwd(m, x[0], gamma, beta)
    close(out1, _ref(x[:1], gamma, beta)[0], what="layernorm of a 1-D vector")


def test_small_scale_and_constant(m):
    """eps sits inside the sqrt: tiny inputs and constant rows behave"""
    x = np.random.default_rng(3).normal(size=(4, 5)) * 1e-3
    gamma, beta = _params(4, 5)
    out, _ = _fwd(m, x, gamma, beta)
    close(out, _ref(x, gamma, beta), what="layernorm of inputs around 1e-3 (eps must be inside the sqrt)")
    const = np.full((2, 5), 7.0)
    out, _ = _fwd(m, const, gamma, beta)
    close(out, np.broadcast_to(beta, (2, 5)), atol=1e-9, what="layernorm of a constant row (should equal beta)")


def test_dx_gradcheck(m):
    """dx matches the numerical gradient"""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(3, 6)) * 2
    gamma, beta = _params(6, 6)
    dout = rng.normal(size=x.shape) + 0.5
    _, cache = _fwd(m, x, gamma, beta)
    res = m.layernorm_backward(dout, cache)
    check(isinstance(res, tuple) and len(res) == 3, "layernorm_backward must return (dx, dgamma, dbeta)")
    same_shape(res[0], x.shape, what="dx")
    gradcheck(lambda z: np.sum(_ref(z, gamma, beta) * dout), x, res[0], what="dx")


def test_param_grads_3d(m):
    """dgamma and dbeta sum over every leading axis of a (B, T, D) input"""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(2, 3, 4))
    gamma, beta = _params(8, 4)
    dout = rng.normal(size=x.shape)
    _, cache = _fwd(m, x, gamma, beta)
    dx, dgamma, dbeta = m.layernorm_backward(dout, cache)
    same_shape(dgamma, (4,), what="dgamma")
    same_shape(dbeta, (4,), what="dbeta")
    gradcheck(lambda g: np.sum(_ref(x, g, beta) * dout), gamma, dgamma, what="dgamma")
    gradcheck(lambda b: np.sum(_ref(x, gamma, b) * dout), beta, dbeta, what="dbeta")
    gradcheck(lambda z: np.sum(_ref(z, gamma, beta) * dout), x, dx, what="dx for 3-D input")


def test_inputs_untouched(m):
    """does not modify x, gamma, beta or dout"""
    rng = np.random.default_rng(9)
    x = rng.normal(size=(3, 4))
    gamma, beta = _params(10, 4)
    _, cache = unchanged(m.layernorm_forward, x, gamma, beta)
    dout = rng.normal(size=(3, 4))
    unchanged(lambda d: m.layernorm_backward(d, cache), dout, what="dout")
