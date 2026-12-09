import numpy as np
from aigym.harness import close, same_shape, unchanged


def _ref(r, v, d, last, g, lam):
    r, v = np.asarray(r, float), np.asarray(v, float)
    nd = 1.0 - np.asarray(d, float)
    vn = np.concatenate([v[1:], (np.zeros(r.shape[1:]) + last)[None]], axis=0)
    delta = r + g * nd * vn - v
    adv = np.zeros_like(r)
    run = np.zeros(r.shape[1:])
    for t in range(len(r) - 1, -1, -1):
        run = delta[t] + g * lam * nd[t] * run
        adv[t] = run
    return adv, adv + v


def _disc(r, d, g, last):
    out = np.zeros_like(r)
    run = np.zeros(r.shape[1:]) + last
    for t in range(len(r) - 1, -1, -1):
        run = r[t] + g * (1.0 - d[t]) * run
        out[t] = run
    return out


def test_small_example(m):
    """two steps, gamma=1, lambda=1, by hand"""
    adv, ret = m.gae(np.array([1.0, 1.0]), np.array([0.5, 0.5]), np.array([False, False]),
                     last_value=0.5, gamma=1.0, lam=1.0)
    close(adv, np.array([2.0, 1.0]), what="advantages")
    close(ret, np.array([2.5, 1.5]), what="returns")


def test_lambda_zero_is_td_error(m):
    """lambda=0 gives the one-step TD error"""
    rng = np.random.default_rng(0)
    r, v = rng.normal(size=8), rng.normal(size=8)
    d = np.zeros(8, bool)
    d[3] = True
    last = 0.7
    vn = np.append(v[1:], last)
    want = r + 0.9 * (1.0 - d) * vn - v
    adv, _ = m.gae(r, v, d, last, gamma=0.9, lam=0.0)
    close(adv, want, what="advantages with lambda=0")


def test_lambda_one_is_return_minus_value(m):
    """lambda=1 gives discounted return minus value"""
    rng = np.random.default_rng(1)
    r, v = rng.normal(size=(10, 3)), rng.normal(size=(10, 3))
    d = rng.random((10, 3)) < 0.25
    last = rng.normal(size=3)
    adv, ret = m.gae(r, v, d, last, gamma=0.95, lam=1.0)
    close(adv, _disc(r, d, 0.95, last) - v, what="advantages with lambda=1")
    close(ret, _disc(r, d, 0.95, last), what="returns with lambda=1")


def test_done_cuts_bootstrap(m):
    """after a done, the next episode's values and rewards do not leak back"""
    r = np.array([0.0, 1.0, 100.0])
    v = np.array([0.0, 0.0, 50.0])
    d = np.array([False, True, False])
    adv, _ = m.gae(r, v, d, last_value=0.0, gamma=1.0, lam=1.0)
    close(adv[:2], np.array([1.0, 1.0]), what="advantages of the first episode")


def test_batched_random(m):
    """(T, N) rollouts match the reference for gamma=0.99, lambda=0.95"""
    rng = np.random.default_rng(2)
    T, N = 16, 4
    r, v = rng.normal(size=(T, N)), rng.normal(size=(T, N))
    d = rng.random((T, N)) < 0.1
    last = rng.normal(size=N)
    adv, ret = m.gae(r, v, d, last)
    same_shape(adv, (T, N), what="advantages")
    same_shape(ret, (T, N), what="returns")
    want_adv, want_ret = _ref(r, v, d, last, 0.99, 0.95)
    close(adv, want_adv, what="advantages")
    close(ret, want_ret, what="returns")


def test_truncated_tail(m):
    """last_value bootstraps a rollout that stops mid-episode"""
    r = np.zeros(3)
    v = np.zeros(3)
    d = np.zeros(3, bool)
    adv, _ = m.gae(r, v, d, last_value=10.0, gamma=0.5, lam=1.0)
    close(adv, np.array([1.25, 2.5, 5.0]), what="advantages from the bootstrap alone")


def test_inputs_untouched(m):
    """does not modify rewards, values or dones"""
    rng = np.random.default_rng(3)
    r, v = rng.normal(size=6), rng.normal(size=6)
    d = rng.random(6) < 0.3
    unchanged(lambda a, b, c: m.gae(a, b, c, 0.0), r, v, d)
