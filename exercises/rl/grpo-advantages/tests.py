import numpy as np
from aigym.harness import check, close, same_shape, raises, unchanged


def _ref_adv(r, G, eps=1e-4, scale=True):
    g = r.reshape(-1, G)
    a = g - g.mean(1, keepdims=True)
    if scale:
        a = a / (g.std(1, ddof=1, keepdims=True) + eps)
    return a.ravel()


def test_small_group(m):
    """two groups of four, by hand"""
    r = np.array([1.0, 0.0, 0.0, 1.0, 5.0, 5.0, 5.0, 5.0])
    got = m.group_advantages(r, 4)
    s = np.std([1, 0, 0, 1], ddof=1)
    want = np.array([0.5, -0.5, -0.5, 0.5]) / (s + 1e-4)
    close(got, np.concatenate([want, np.zeros(4)]), what="advantages")


def test_groups_are_independent(m):
    """each prompt is normalized only against its own completions"""
    rng = np.random.default_rng(0)
    r = rng.normal(size=(6, 8)) + np.arange(6)[:, None] * 10.0  # prompts of very different difficulty
    got = m.group_advantages(r.ravel(), 8)
    same_shape(got, (48,), what="advantages")
    close(got, _ref_adv(r.ravel(), 8), what="advantages")


def test_equal_rewards_give_zero(m):
    """a group with identical rewards gets 0 advantage, not nan"""
    got = m.group_advantages(np.array([1.0, 1.0, 1.0, 0.0, 1.0, 0.0]), 3)
    close(got[:3], np.zeros(3), what="advantages of the all-equal group")
    check(np.all(np.isfinite(got)), "advantages contain nan/inf")


def test_center_only(m):
    """scale=False only subtracts the group mean"""
    r = np.array([3.0, 1.0, 2.0, 10.0, 0.0, 2.0])
    close(m.group_advantages(r, 3, scale=False), np.array([1.0, -1.0, 0.0, 6.0, -4.0, -2.0]),
          what="centered advantages")


def test_bad_group_size(m):
    """group_size < 2 or not dividing B raises ValueError"""
    raises(ValueError, m.group_advantages, np.zeros(6), 4)
    raises(ValueError, m.group_advantages, np.zeros(6), 1)


def test_k3_values(m):
    """k3 matches exp(r) - r - 1 with r = ref - logp, and is never negative"""
    close(m.k3_kl(np.array([[-1.0, -2.0]]), np.array([[-1.0, -1.0]])),
          np.array([[0.0, np.e - 2.0]]), what="k3 for the example")
    rng = np.random.default_rng(1)
    lp = np.log(rng.uniform(0.01, 1.0, (4, 7)))
    ref = np.log(rng.uniform(0.01, 1.0, (4, 7)))
    got = m.k3_kl(lp, ref)
    rr = ref - lp
    close(got, np.exp(rr) - rr - 1.0, what="k3 per token")
    check(np.all(np.asarray(got) >= 0), "k3 must be >= 0 everywhere")


def test_k3_mask(m):
    """padding positions are exactly 0"""
    rng = np.random.default_rng(2)
    lp = np.log(rng.uniform(0.05, 1.0, (3, 5)))
    ref = np.log(rng.uniform(0.05, 1.0, (3, 5)))
    mask = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
    lp[mask == 0] = -1e4  # junk
    got = m.k3_kl(lp, ref, mask)
    check(np.all(np.asarray(got)[mask == 0] == 0.0), "masked tokens must be exactly 0")
    rr = (ref - lp)[mask == 1]
    close(np.asarray(got)[mask == 1], np.exp(rr) - rr - 1.0, what="k3 on real tokens")


def test_inputs_untouched(m):
    """does not modify rewards or log-probs"""
    rng = np.random.default_rng(3)
    unchanged(lambda r: m.group_advantages(r, 4), rng.normal(size=8))
    unchanged(m.k3_kl, rng.normal(size=(2, 3)), rng.normal(size=(2, 3)), np.ones((2, 3)))
