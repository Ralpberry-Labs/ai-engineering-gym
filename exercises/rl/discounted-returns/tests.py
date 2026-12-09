import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _ref(r, d, g, last):
    r = np.asarray(r, dtype=float)
    out = np.zeros_like(r)
    run = np.zeros(r.shape[1:]) + (0.0 if last is None else last)
    for t in range(len(r) - 1, -1, -1):
        run = r[t] + g * (1.0 - d[t]) * run
        out[t] = run
    return out


def test_single_episode(m):
    """sums discounted rewards of one episode"""
    r = np.array([1.0, 1.0, 1.0])
    d = np.array([False, False, False])
    close(m.discounted_returns(r, d, 0.9), np.array([2.71, 1.9, 1.0]), what="returns")
    d_end = np.array([False, False, True])
    close(m.discounted_returns(r, d_end, 0.9), np.array([2.71, 1.9, 1.0]),
          what="returns when the episode ends on the last step")


def test_done_resets(m):
    """a done flag stops the return from reaching the next episode"""
    r = np.array([1.0, 2.0, 3.0, 4.0])
    d = np.array([False, True, False, False])
    close(m.discounted_returns(r, d, 0.5), np.array([2.0, 2.0, 5.0, 4.0]),
          what="returns with an episode ending after step 1")


def test_bootstrap(m):
    """last_value fills in the truncated tail, but not after a done"""
    r = np.array([1.0, 2.0, 3.0, 4.0])
    d = np.array([False, True, False, False])
    close(m.discounted_returns(r, d, 0.5, last_value=10.0), np.array([2.0, 2.0, 7.5, 9.0]),
          what="returns with last_value=10")
    d2 = np.array([False, False, False, True])
    close(m.discounted_returns(r, d2, 0.5, last_value=10.0), _ref(r, d2, 0.5, 0.0),
          what="returns when the last step is done (last_value must be ignored)")


def test_batch(m):
    """(T, N) rollouts with a per-env last_value"""
    rng = np.random.default_rng(0)
    T, N = 12, 5
    r = rng.normal(size=(T, N))
    d = rng.random((T, N)) < 0.2
    last = rng.normal(size=N)
    got = m.discounted_returns(r, d, 0.97, last_value=last)
    same_shape(got, (T, N), what="returns")
    close(got, _ref(r, d, 0.97, last), what="batched returns")


def test_gamma_extremes(m):
    """gamma=0 gives the rewards, gamma=1 gives plain sums"""
    r = np.array([1.0, -2.0, 3.0, 0.5])
    d = np.zeros(4, dtype=bool)
    close(m.discounted_returns(r, d, 0.0, last_value=7.0), r, what="gamma=0")
    close(m.discounted_returns(r, d, 1.0), np.array([2.5, 1.5, 3.5, 0.5]), what="gamma=1")


def test_int_and_empty(m):
    """int rewards give float returns; T=0 gives an empty array"""
    got = m.discounted_returns(np.array([1, 1]), np.array([False, False]), 0.5)
    check(np.asarray(got).dtype == np.float64, f"dtype must be float64, got {np.asarray(got).dtype}")
    close(got, np.array([1.5, 1.0]), what="int rewards")
    e = m.discounted_returns(np.zeros((0, 3)), np.zeros((0, 3), dtype=bool), 0.9,
                             last_value=np.ones(3))
    same_shape(e, (0, 3), what="empty rollout")


def test_inputs_untouched(m):
    """does not modify rewards, dones or last_value"""
    rng = np.random.default_rng(1)
    r = rng.normal(size=(6, 2))
    d = rng.random((6, 2)) < 0.3
    last = np.array([1.0, -1.0])
    unchanged(lambda a, b, c: m.discounted_returns(a, b, 0.9, last_value=c), r, d, last)
