import math
import numpy as np
from aigym.harness import check, close


def _norm(d):
    return math.sqrt(sum(float(np.sum(v * v)) for v in d.values()))


def _clip(m, g, max_norm):
    out = m.clip_grad_norm(g, max_norm)
    check(isinstance(out, tuple) and len(out) == 2, "clip_grad_norm must return (clipped_grads, total_norm)")
    c, n = out
    check(isinstance(c, dict) and set(c) == set(g), f"clipped grads must be a dict with keys {sorted(g)}")
    return c, float(n)


def test_clip_small_example(m):
    """clips a 3-4-5 gradient to unit norm"""
    g = {"W": np.array([[3.0, 0.0]]), "b": np.array([0.0, 4.0])}
    c, n = _clip(m, g, 1.0)
    close(n, 5.0, what="total_norm (global norm before clipping)")
    close(c["W"], np.array([[0.6, 0.0]]), rtol=1e-5, what="clipped W")
    close(c["b"], np.array([0.0, 0.8]), rtol=1e-5, what="clipped b")


def test_clip_is_global(m):
    """one shared factor for all tensors, so the direction is kept"""
    rng = np.random.default_rng(0)
    g = {"W1": rng.normal(size=(4, 3)) * 0.4, "b1": rng.normal(size=3) * 0.1, "W2": rng.normal(size=(3, 2)) * 2}
    total = _norm(g)
    c, n = _clip(m, g, 1.0)
    close(n, total, what="total_norm")
    close(_norm(c), 1.0, rtol=1e-5, what="global norm after clipping")
    for k in g:
        close(c[k], g[k] / (total + 1e-6), rtol=1e-6, what=f"clipped {k} (every tensor scaled by max_norm / total_norm)")


def test_no_clip_when_small(m):
    """gradients under max_norm are returned unchanged, never scaled up"""
    g = {"a": np.array([0.1, -0.2]), "b": np.array([[0.05]])}
    c, n = _clip(m, g, 5.0)
    close(n, _norm(g), what="total_norm")
    for k in g:
        close(c[k], g[k], what=f"{k} when the norm is already below max_norm")


def test_clip_pure_and_zero(m):
    """does not modify the input dict, and zero gradients stay finite"""
    rng = np.random.default_rng(1)
    g = {"a": rng.normal(size=(3, 3)) * 10, "b": rng.normal(size=4) * 10}
    saved = {k: v.copy() for k, v in g.items()}
    m.clip_grad_norm(g, 1.0)
    for k in g:
        check(np.array_equal(g[k], saved[k]), f"clip_grad_norm changed grads['{k}'] in place; return new arrays")
    c, n = _clip(m, {"z": np.zeros(5)}, 1.0)
    close(n, 0.0, what="total_norm of zero gradients")
    close(c["z"], np.zeros(5), what="clipped zero gradients")


def test_warmup(m):
    """linear warmup: step 0 is max_lr/warmup, step warmup-1 is max_lr"""
    lrs = [m.lr_schedule(s, 6e-4, 4, 100) for s in range(4)]
    close(np.array(lrs, dtype=float), np.array([1.5e-4, 3e-4, 4.5e-4, 6e-4]),
          what="lr for steps 0..3 with warmup_steps=4")


def test_cosine_decay(m):
    """cosine decay from max_lr at the end of warmup to min_lr at total_steps"""
    args = dict(max_lr=1e-3, warmup_steps=10, total_steps=110, min_lr=1e-4)
    close(m.lr_schedule(10, **args), 1e-3, what="lr at step = warmup_steps")
    close(m.lr_schedule(60, **args), 5.5e-4, what="lr halfway through the decay")
    close(m.lr_schedule(35, **args), 1e-4 + 0.45e-3 * (1 + math.cos(math.pi / 4)),
          what="lr a quarter of the way through the decay")
    close(m.lr_schedule(110, **args), 1e-4, what="lr at total_steps")
    close(m.lr_schedule(500, **args), 1e-4, what="lr after total_steps")


def test_shape_of_schedule(m):
    """rises during warmup, never rises after, and works with no warmup"""
    lrs = np.array([m.lr_schedule(s, 3e-4, 20, 200, 3e-5) for s in range(230)], dtype=float)
    check(np.all(np.diff(lrs[:20]) > 0), "lr must strictly increase during warmup")
    check(np.all(np.diff(lrs[19:]) <= 1e-15), "lr must never increase after warmup")
    check(abs(lrs.max() - 3e-4) < 1e-12, f"peak lr is {lrs.max():.3g}, expected max_lr = 3e-4")
    close(m.lr_schedule(0, 1.0, 0, 10), 1.0, what="lr at step 0 with warmup_steps=0")
    close(m.lr_schedule(5, 1.0, 0, 10), 0.5, what="lr at step 5 of 10 with no warmup")
