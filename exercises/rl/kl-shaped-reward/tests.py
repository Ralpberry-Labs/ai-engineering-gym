import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _ref(lp, ref, mask, s, c):
    B, L = mask.shape
    kl = np.zeros((B, L))
    rw = np.zeros((B, L))
    for b in range(B):
        idx = [t for t in range(L) if mask[b, t]]
        for t in idx:
            kl[b, t] = lp[b, t] - ref[b, t]
            rw[b, t] = -c * kl[b, t]
        if idx:
            rw[b, idx[-1]] += s[b]
    return rw, kl


def _batch(seed, B, L):
    rng = np.random.default_rng(seed)
    lp = np.log(rng.uniform(0.05, 1.0, (B, L)))
    ref = np.log(rng.uniform(0.05, 1.0, (B, L)))
    return lp, ref, rng.normal(size=B)


def test_small_example(m):
    """one right-padded row, by hand"""
    lp = np.array([[-1.0, -2.0, -1.5, 0.0]])
    ref = np.array([[-1.5, -2.0, -1.0, 0.0]])
    rw, kl = m.kl_shaped_rewards(lp, ref, np.array([[1, 1, 1, 0]]), np.array([2.0]), kl_coef=0.1)
    close(kl, np.array([[0.5, 0.0, -0.5, 0.0]]), what="kl")
    close(rw, np.array([[-0.05, 0.0, 2.05, 0.0]]), what="rewards")


def test_right_padding(m):
    """the score lands on each row's last real token"""
    lp, ref, s = _batch(0, 4, 6)
    mask = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0]])
    rw, kl = m.kl_shaped_rewards(lp, ref, mask, s, kl_coef=0.05)
    want_rw, want_kl = _ref(lp, ref, mask, s, 0.05)
    same_shape(rw, (4, 6), what="rewards")
    close(rw, want_rw, what="rewards (right padding)")
    close(kl, want_kl, what="kl (right padding)")


def test_left_padding(m):
    """left-padded rows: the last real token is the last column"""
    lp, ref, s = _batch(1, 3, 5)
    mask = np.array([[0, 0, 1, 1, 1], [0, 0, 0, 0, 1], [0, 1, 1, 1, 1]])
    rw, _ = m.kl_shaped_rewards(lp, ref, mask, s, kl_coef=0.1)
    close(rw, _ref(lp, ref, mask, s, 0.1)[0], what="rewards (left padding)")


def test_padding_junk_ignored(m):
    """junk (even -inf) in padded log-probs never reaches the output"""
    lp, ref, s = _batch(2, 2, 5)
    mask = np.array([[1, 1, 1, 0, 0], [0, 1, 1, 1, 0]])
    lp[mask == 0] = -np.inf
    ref[mask == 0] = 3.0
    rw, kl = m.kl_shaped_rewards(lp, ref, mask, s, kl_coef=0.2)
    check(np.all(np.isfinite(rw)) and np.all(np.isfinite(kl)), "padding leaked nan/inf into the output")
    check(np.all(np.asarray(rw)[mask == 0] == 0) and np.all(np.asarray(kl)[mask == 0] == 0),
          "padding positions must be exactly 0")
    lp2 = np.where(mask == 1, lp, 0.0)
    ref2 = np.where(mask == 1, ref, 0.0)
    close(rw, _ref(lp2, ref2, mask, s, 0.2)[0], what="rewards with junk padding")


def test_row_sums(m):
    """each row sums to score - kl_coef * total KL"""
    lp, ref, s = _batch(3, 8, 10)
    rng = np.random.default_rng(4)
    lengths = rng.integers(1, 11, size=8)
    mask = (np.arange(10)[None, :] < lengths[:, None]).astype(int)
    rw, kl = m.kl_shaped_rewards(lp, ref, mask, s, kl_coef=0.3)
    want = s - 0.3 * ((lp - ref) * mask).sum(axis=1)
    close(np.asarray(rw).sum(axis=1), want, what="row sums of rewards")


def test_empty_row_and_zero_coef(m):
    """an all-padding row is all zeros; kl_coef=0 leaves only the scores"""
    lp, ref, s = _batch(5, 3, 4)
    mask = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]])
    rw, _ = m.kl_shaped_rewards(lp, ref, mask, s, kl_coef=0.0)
    want = np.zeros((3, 4))
    want[0, 1] = s[0]
    want[2, 3] = s[2]
    close(rw, want, what="rewards with kl_coef=0 and an empty row")


def test_inputs_untouched(m):
    """does not modify log-probs, mask or scores"""
    lp, ref, s = _batch(6, 2, 3)
    unchanged(m.kl_shaped_rewards, lp, ref, np.array([[1, 1, 0], [1, 1, 1]]), s)
