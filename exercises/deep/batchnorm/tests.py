import numpy as np
from aigym.harness import check, close, same_shape, gradcheck

EPS = 1e-5


def _data(seed, N=6, D=4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N, D)) * rng.uniform(0.5, 5, size=D) + rng.normal(size=D) * 10
    return x, rng.normal(size=D), rng.normal(size=D), rng.normal(size=D), rng.uniform(0.5, 2, size=D)


def _ref_train(x, gamma, beta):
    mu, var = x.mean(0), x.var(0)
    return gamma * (x - mu) / np.sqrt(var + EPS) + beta


def _fwd(m, *args, **kw):
    out = m.batchnorm_forward(*args, **kw)
    check(isinstance(out, tuple) and len(out) == 4,
          "batchnorm_forward must return (out, cache, new_running_mean, new_running_var)")
    return out


def test_train_normalizes(m):
    """train mode gives each feature mean 0 and variance 1 (gamma=1, beta=0)"""
    x = _data(0)[0]
    D = x.shape[1]
    out, _, _, _ = _fwd(m, x, np.ones(D), np.zeros(D), np.zeros(D), np.ones(D))
    same_shape(out, x.shape, what="out")
    close(out.mean(axis=0), np.zeros(D), atol=1e-10, what="per-feature mean of out")
    close(out.var(axis=0), np.ones(D), rtol=1e-4, what="per-feature (biased) variance of out")


def test_gamma_beta(m):
    """gamma scales and beta shifts the normalized values"""
    x, gamma, beta, rm, rv = _data(1)
    out, _, _, _ = _fwd(m, x, gamma, beta, rm, rv)
    close(out, _ref_train(x, gamma, beta), what="out = gamma * x_hat + beta")


def test_running_stats_update(m):
    """running stats move toward the batch stats by `momentum`"""
    x, gamma, beta, rm, rv = _data(2)
    _, _, nrm, nrv = _fwd(m, x, gamma, beta, rm, rv, momentum=0.2)
    close(nrm, 0.8 * rm + 0.2 * x.mean(0), what="new running_mean (0.8 * old + 0.2 * batch mean)")
    close(nrv, 0.8 * rv + 0.2 * x.var(0), what="new running_var (0.8 * old + 0.2 * biased batch var)")


def test_eval_uses_running_stats(m):
    """eval mode normalizes with the running stats and leaves them unchanged"""
    x, gamma, beta, rm, rv = _data(3)
    out, cache, nrm, nrv = _fwd(m, x, gamma, beta, rm, rv, train=False)
    close(out, gamma * (x - rm) / np.sqrt(rv + EPS) + beta, what="eval-mode out")
    close(nrm, rm, what="running_mean after eval")
    close(nrv, rv, what="running_var after eval")
    one, _, _, _ = _fwd(m, x[:1], gamma, beta, rm, rv, train=False)
    close(one, out[:1], what="eval output for a batch of one (must not depend on the batch)")


def test_dx_gradcheck(m):
    """dx matches the numerical gradient"""
    x, gamma, beta, rm, rv = _data(4, N=5, D=3)
    dout = np.random.default_rng(40).normal(size=x.shape)
    _, cache, _, _ = _fwd(m, x, gamma, beta, rm, rv)
    out = m.batchnorm_backward(dout, cache)
    check(isinstance(out, tuple) and len(out) == 3, "batchnorm_backward must return (dx, dgamma, dbeta)")
    dx = out[0]
    same_shape(dx, x.shape, what="dx")
    gradcheck(lambda z: np.sum(_ref_train(z, gamma, beta) * dout), x, dx, what="dx")


def test_dgamma_dbeta_gradcheck(m):
    """dgamma and dbeta match the numerical gradient"""
    x, gamma, beta, rm, rv = _data(5, N=7, D=3)
    dout = np.random.default_rng(50).normal(size=x.shape)
    _, cache, _, _ = _fwd(m, x, gamma, beta, rm, rv)
    _, dgamma, dbeta = m.batchnorm_backward(dout, cache)
    gradcheck(lambda g: np.sum(_ref_train(x, g, beta) * dout), gamma, dgamma, what="dgamma")
    gradcheck(lambda b: np.sum(_ref_train(x, gamma, b) * dout), beta, dbeta, what="dbeta")


def test_inputs_untouched(m):
    """does not modify x, gamma, beta or the running stats"""
    x, gamma, beta, rm, rv = _data(6)
    args = [x, gamma, beta, rm, rv]
    copies = [a.copy() for a in args]
    names = ["x", "gamma", "beta", "running_mean", "running_var"]
    for train in (True, False):
        _fwd(m, *args, train=train)
        for n, a, c in zip(names, args, copies):
            check(np.array_equal(a, c), f"batchnorm_forward(train={train}) changed {n} in place; return new arrays")
