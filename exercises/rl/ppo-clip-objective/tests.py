import numpy as np
from aigym.harness import check, close, unchanged


def _ref(lpn, lpo, A, v, vo, R, H, mask, eps=0.2, vc=0.2, c1=0.5, c2=0.01):
    mm = lambda x: np.sum(x * mask) / max(mask.sum(), 1.0)
    lr = lpn - lpo
    r = np.exp(lr)
    pg = -np.minimum(r * A, np.clip(r, 1 - eps, 1 + eps) * A)
    e = (v - R) ** 2
    if vc is not None:
        e = np.maximum(e, (vo + np.clip(v - vo, -vc, vc) - R) ** 2)
    st = {"policy_loss": mm(pg), "value_loss": mm(0.5 * e), "entropy": mm(H),
          "clip_frac": mm((np.abs(r - 1) > eps) * 1.0), "approx_kl": mm(r - 1 - lr)}
    return st["policy_loss"] + c1 * st["value_loss"] - c2 * st["entropy"], st


def _batch(seed, shape):
    rng = np.random.default_rng(seed)
    lpo = np.log(rng.uniform(0.05, 0.95, shape))
    lpn = lpo + rng.normal(0, 0.3, shape)
    A = rng.normal(size=shape)
    vo = rng.normal(size=shape)
    v = vo + rng.normal(0, 0.4, shape)
    R = rng.normal(size=shape)
    H = rng.uniform(0.1, 2.0, shape)
    return lpn, lpo, A, v, vo, R, H


def _check_stats(got, want, label):
    check(isinstance(got, dict), f"stats must be a dict, got {type(got).__name__}")
    for k, w in want.items():
        check(k in got, f"stats is missing '{k}'")
        close(got[k], w, what=f"{label}: stats['{k}']")


def test_no_change_ratio_one(m):
    """with new == old policy: loss is -mean(A), nothing clipped, KL 0"""
    lp = np.log(np.array([0.2, 0.5, 0.9]))
    A = np.array([1.0, -2.0, 4.0])
    z = np.zeros(3)
    loss, st = m.ppo_loss(lp, lp, A, z, z, z, z)
    check(isinstance(loss, float), f"loss must be a Python float, got {type(loss).__name__}")
    close(st["policy_loss"], -1.0, what="policy_loss")
    close(st["clip_frac"], 0.0, what="clip_frac")
    close(st["approx_kl"], 0.0, what="approx_kl")


def test_clipping_is_pessimistic(m):
    """clips good-action gains but keeps bad-action penalties"""
    lpo = np.log(np.array([0.5, 0.5, 0.5]))
    lpn = np.log(np.array([0.75, 0.25, 0.75]))
    A = np.array([1.0, -1.0, -1.0])
    z = np.zeros(3)
    _, st = m.ppo_loss(lpn, lpo, A, z, z, z, z)
    close(st["policy_loss"], (-1.2 + 0.8 + 1.5) / 3, what="policy_loss (per entry -1.2, 0.8, 1.5)")
    close(st["clip_frac"], 1.0, what="clip_frac")


def test_value_clipping(m):
    """value loss takes the larger of clipped and unclipped errors"""
    vo = np.array([0.0, 0.0])
    v = np.array([1.0, 0.1])
    R = np.array([1.0, -1.0])
    z = np.zeros(2)
    _, st = m.ppo_loss(z, z, z, v, vo, R, z, vf_clip=0.2)
    # entry 0: unclipped 0, clipped (0.2 - 1)^2 = 0.64 -> 0.64 ; entry 1: (1.1)^2 vs (1.1)^2
    close(st["value_loss"], 0.5 * (0.64 + 1.21) / 2, what="value_loss with vf_clip=0.2")
    _, st = m.ppo_loss(z, z, z, v, vo, R, z, vf_clip=None)
    close(st["value_loss"], 0.5 * (0.0 + 1.21) / 2, what="value_loss with vf_clip=None")


def test_random_batch(m):
    """total loss and every stat match the reference on a (B,) batch"""
    args = _batch(0, (64,))
    ones = np.ones(64)
    loss, st = m.ppo_loss(*args)
    want_loss, want = _ref(*args, ones)
    close(loss, want_loss, what="loss")
    _check_stats(st, want, "(B,) batch")


def test_token_mask(m):
    """(B, L) tokens: padding is ignored, whatever it holds"""
    args = list(_batch(1, (4, 6)))
    mask = np.ones((4, 6))
    mask[0, 4:] = 0
    mask[2, 1:] = 0
    mask[3, :] = 0
    for a in args:
        a[mask == 0] = 37.0  # junk in the padding
    loss, st = m.ppo_loss(*args, mask=mask, clip_eps=0.1, ent_coef=0.05)
    want_loss, want = _ref(*args, mask, eps=0.1, c2=0.05)
    close(loss, want_loss, what="loss with padding")
    _check_stats(st, want, "masked tokens")


def test_entropy_bonus(m):
    """more entropy lowers the loss by ent_coef per unit"""
    args = list(_batch(2, (16,)))
    loss_a, _ = m.ppo_loss(*args, ent_coef=0.1)
    args[6] = args[6] + 1.0
    loss_b, st = m.ppo_loss(*args, ent_coef=0.1)
    close(loss_a - loss_b, 0.1, what="loss drop from +1 entropy everywhere")


def test_inputs_untouched(m):
    """does not modify any input array"""
    args = _batch(3, (5,))
    mask = np.array([1.0, 1.0, 0.0, 1.0, 0.0])
    unchanged(lambda *a: m.ppo_loss(*a[:7], mask=a[7]), *args, mask)
