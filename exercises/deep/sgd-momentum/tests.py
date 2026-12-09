import copy
import numpy as np
from aigym.harness import check, close


def _run(m, p, g, steps, **kw):
    s = m.sgd_init(p)
    for _ in range(steps):
        p, s = m.sgd_step(p, g, s, **kw)
    return p, s


def _ref(p, g, steps, lr, momentum, nesterov=False, wd=0.0):
    p = p.copy()
    v = np.zeros_like(p)
    for _ in range(steps):
        gg = g + wd * p
        v = momentum * v + gg
        p = p - lr * (gg + momentum * v if nesterov else v)
    return p, v


def test_init_state(m):
    """sgd_init gives zero velocities with the parameter shapes"""
    p = {"W": np.ones((2, 3)), "b": np.ones(3)}
    s = m.sgd_init(p)
    check(isinstance(s, dict) and "v" in s, "state must be a dict with key 'v'")
    check(set(s["v"]) == {"W", "b"}, f"state['v'] keys are {sorted(s['v'])}, expected ['W', 'b']")
    close(s["v"]["W"], np.zeros((2, 3)), what="initial velocity for W")
    close(s["v"]["b"], np.zeros(3), what="initial velocity for b")


def test_plain_sgd(m):
    """momentum=0 is plain gradient descent"""
    p = {"w": np.array([1.0, -2.0, 3.0])}
    g = {"w": np.array([0.5, 0.5, -1.0])}
    p2, _ = m.sgd_step(p, g, m.sgd_init(p), lr=0.1, momentum=0.0)
    close(p2["w"], np.array([0.95, -2.05, 3.1]), what="params after one plain SGD step")


def test_momentum_builds_up(m):
    """momentum velocity carries over between steps"""
    p = {"w": np.array([1.0, -2.0])}
    g = {"w": np.array([0.5, 0.5])}
    want_p, want_v = _ref(p["w"], g["w"], 3, 0.1, 0.9)
    p3, s3 = _run(m, p, g, 3, lr=0.1, momentum=0.9)
    close(s3["v"]["w"], want_v, what="velocity after 3 steps (0.5, 0.95, 1.355)")
    close(p3["w"], want_p, what="params after 3 momentum steps")


def test_nesterov(m):
    """nesterov=True uses g + momentum * v as the step"""
    rng = np.random.default_rng(0)
    w0, gw = rng.normal(size=(3, 2)), rng.normal(size=(3, 2))
    want_p, _ = _ref(w0, gw, 4, 0.05, 0.8, nesterov=True)
    p, _ = _run(m, {"w": w0}, {"w": gw}, 4, lr=0.05, momentum=0.8, nesterov=True)
    close(p["w"], want_p, what="params after 4 Nesterov steps")


def test_weight_decay(m):
    """weight decay is added to the gradient before the momentum update"""
    rng = np.random.default_rng(1)
    w0, gw = rng.normal(size=4), rng.normal(size=4)
    want_p, want_v = _ref(w0, gw, 3, 0.1, 0.9, wd=0.01)
    p, s = _run(m, {"w": w0}, {"w": gw}, 3, lr=0.1, momentum=0.9, weight_decay=0.01)
    close(s["v"]["w"], want_v, what="velocity with weight_decay=0.01")
    close(p["w"], want_p, what="params with weight_decay=0.01")


def test_pure_function(m):
    """does not modify params, grads or state"""
    rng = np.random.default_rng(2)
    p = {"W": rng.normal(size=(3, 3)), "b": rng.normal(size=3)}
    g = {"W": rng.normal(size=(3, 3)), "b": rng.normal(size=3)}
    s = m.sgd_init(p)
    p1, s1 = m.sgd_step(p, g, s, lr=0.1)
    saved = copy.deepcopy((p, g, s, p1, s1))
    m.sgd_step(p1, g, s1, lr=0.1)
    for name, before, after in zip(["params", "grads", "state", "params from step 1", "state from step 1"],
                                   saved, (p, g, s, p1, s1)):
        same = all(np.array_equal(a, b) for a, b in zip(_leaves(before), _leaves(after)))
        check(same, f"sgd_step changed the caller's {name}; build new arrays instead of updating in place")


def _leaves(d):
    if isinstance(d, dict):
        return [x for k in sorted(d) for x in _leaves(d[k])]
    return [d]


def test_minimizes_quadratic(m):
    """momentum reaches the minimum of an ill-conditioned quadratic"""
    # f(w) = 0.5 * sum(c * (w - t)^2), curvatures 1 and 50
    c, t = np.array([1.0, 50.0]), np.array([3.0, -1.0])
    p = {"w": np.zeros(2)}
    s = m.sgd_init(p)
    for _ in range(200):
        p, s = m.sgd_step(p, {"w": c * (p["w"] - t)}, s, lr=0.02, momentum=0.9)
    close(p["w"], t, atol=1e-3, what="w after 200 momentum steps (minimum is [3, -1])")
