import copy
import numpy as np
from aigym.harness import check, close


def _ref(p, grads_seq, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
    p = p.copy()
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    for t, g in enumerate(grads_seq, start=1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        p = p - lr * (mh / (np.sqrt(vh) + eps) + wd * p)
    return p, m, v


def _leaves(d):
    if isinstance(d, dict):
        return [x for k in sorted(d) for x in _leaves(d[k])]
    return [d]


def test_init_state(m):
    """adam_init gives t=0 and zero moments with the parameter shapes"""
    p = {"W": np.ones((2, 3)), "b": np.ones(3)}
    s = m.adam_init(p)
    check(isinstance(s, dict) and {"t", "m", "v"} <= set(s), "state must be a dict with keys 't', 'm', 'v'")
    check(s["t"] == 0, f"initial t is {s['t']}, expected 0")
    for key in ("m", "v"):
        check(set(s[key]) == {"W", "b"}, f"state['{key}'] keys are {sorted(s[key])}, expected ['W', 'b']")
        close(s[key]["W"], np.zeros((2, 3)), what=f"initial {key}['W']")


def test_first_step_size(m):
    """the first step moves every weight by about lr, whatever the gradient scale"""
    p = {"w": np.array([1.0, -1.0, 0.5, 2.0])}
    g = {"w": np.array([0.001, -20.0, 3.0, -1e-4])}
    p1, s1 = m.adam_step(p, g, m.adam_init(p), lr=0.1)
    close(p1["w"], p["w"] - 0.1 * np.sign(g["w"]), rtol=1e-5, atol=1e-5,
          what="params after the first Adam step (bias correction makes |step| = lr)")
    check(s1["t"] == 1, f"state['t'] after one step is {s1['t']}, expected 1")


def test_several_steps(m):
    """three steps with changing gradients match the reference"""
    rng = np.random.default_rng(0)
    w0 = rng.normal(size=(3, 2))
    gs = [rng.normal(size=(3, 2)) * s for s in (1.0, 0.1, 5.0)]
    want_p, want_m, want_v = _ref(w0, gs, lr=0.01)
    p, s = {"w": w0}, m.adam_init({"w": w0})
    for g in gs:
        p, s = m.adam_step(p, {"w": g}, s, lr=0.01)
    check(s["t"] == 3, f"state['t'] after 3 steps is {s['t']}, expected 3")
    close(s["m"]["w"], want_m, what="first moment m after 3 steps")
    close(s["v"]["w"], want_v, what="second moment v after 3 steps")
    close(p["w"], want_p, what="params after 3 steps")


def test_decoupled_weight_decay(m):
    """with zero gradient, AdamW shrinks weights by exactly lr * weight_decay"""
    w0 = np.array([2.0, -4.0, 0.5])
    p = {"w": w0}
    p1, _ = m.adam_step(p, {"w": np.zeros(3)}, m.adam_init(p), lr=0.01, weight_decay=0.1)
    close(p1["w"], w0 * (1 - 0.01 * 0.1), rtol=1e-9,
          what="params after one step with zero grad and weight_decay=0.1 (should be p * (1 - lr*wd))")


def test_weight_decay_with_grads(m):
    """weight decay combines with the Adam update over several steps"""
    rng = np.random.default_rng(1)
    w0 = rng.normal(size=5)
    gs = [rng.normal(size=5) for _ in range(4)]
    want, _, _ = _ref(w0, gs, lr=0.05, wd=0.2)
    p, s = {"w": w0}, m.adam_init({"w": w0})
    for g in gs:
        p, s = m.adam_step(p, {"w": g}, s, lr=0.05, weight_decay=0.2)
    close(p["w"], want, what="params after 4 AdamW steps with weight_decay=0.2")


def test_pure_function(m):
    """does not modify params, grads or state"""
    rng = np.random.default_rng(2)
    p = {"W": rng.normal(size=(3, 3)), "b": rng.normal(size=3)}
    g = {"W": rng.normal(size=(3, 3)), "b": rng.normal(size=3)}
    s = m.adam_init(p)
    p1, s1 = m.adam_step(p, g, s, lr=0.1)
    saved = copy.deepcopy((p, g, s, p1, s1))
    m.adam_step(p1, g, s1, lr=0.1)
    names = ["params", "grads", "state", "params from step 1", "state from step 1"]
    for name, before, after in zip(names, saved, (p, g, s, p1, s1)):
        b, a = _leaves(before), _leaves(after)
        same = len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(b, a))
        check(same, f"adam_step changed the caller's {name}; build new dicts and arrays instead")


def test_minimizes_rosenbrock(m):
    """Adam makes steady progress on the Rosenbrock valley"""
    def grad(w):
        x, y = w
        return np.array([-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)])
    p = {"w": np.array([-1.0, 1.0])}
    s = m.adam_init(p)
    for _ in range(3000):
        p, s = m.adam_step(p, {"w": grad(p["w"])}, s, lr=0.02)
    close(p["w"], np.array([1.0, 1.0]), atol=0.02, what="w after 3000 Adam steps (minimum is [1, 1])")
