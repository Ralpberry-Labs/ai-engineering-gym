import numpy as np
from aigym.harness import check, close, same_shape


def _naive(q, k, v, allowed=None):
    s = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    if allowed is not None:
        s = np.where(allowed, s, -np.inf)
    mx = s.max(-1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    e = np.exp(s - mx)
    tot = e.sum(-1, keepdims=True)
    out = e @ v / np.where(tot == 0, 1, tot)
    with np.errstate(divide="ignore"):
        lse = (mx + np.log(tot))[..., 0]
    return out, lse


def _qkv(seed, lead=(2, 3), T=6, S=10, d=8, dv=5, scale=1.0):
    r = np.random.default_rng(seed)
    return (r.normal(size=lead + (T, d)) * scale, r.normal(size=lead + (S, d)),
            r.normal(size=lead + (S, dv)))


def test_one_block(m):
    """a block as big as the sequence is plain attention"""
    q, k, v = _qkv(0)
    out, lse = m.flash_attention(q, k, v, block_size=64)
    same_shape(out, (2, 3, 6, 5), what="out")
    same_shape(lse, (2, 3, 6), what="lse")
    close(out, _naive(q, k, v)[0], what="out with a single block")


def test_many_blocks(m):
    """block sizes 1, 2 and 5 all match naive attention"""
    q, k, v = _qkv(1, scale=3.0)
    want = _naive(q, k, v)[0]
    for bs in (1, 2, 5):
        out, _ = m.flash_attention(q, k, v, block_size=bs)
        close(out, want, what=f"out with block_size={bs} (rescale old totals when the max grows)")


def test_ragged_last_block(m):
    """block sizes that do not divide S (3, 4, 7) still cover every key"""
    q, k, v = _qkv(2)
    want = _naive(q, k, v)[0]
    for bs in (3, 4, 7):
        out, _ = m.flash_attention(q, k, v, block_size=bs)
        close(out, want, what=f"out with block_size={bs}, S=10")


def test_logsumexp(m):
    """lse is the log-sum-exp of each query's scaled scores"""
    q, k, v = _qkv(3, scale=2.0)
    _, want = _naive(q, k, v)
    for bs in (2, 10):
        _, lse = m.flash_attention(q, k, v, block_size=bs)
        close(lse, want, what=f"lse with block_size={bs}")


def test_causal_blocks(m):
    """causal attention with blocks matches the masked reference"""
    q, k, v = _qkv(4, T=10, S=10)
    allowed = np.tril(np.ones((10, 10), dtype=bool))
    want = _naive(q, k, v, allowed)[0]
    for bs in (3, 4):
        out, _ = m.flash_attention(q, k, v, block_size=bs, causal=True)
        close(out, want, what=f"causal out with block_size={bs}")


def test_left_padding_mask(m):
    """early blocks that are fully masked do not produce nan"""
    q, k, v = _qkv(5, lead=(2,), T=4, S=8)
    keep = np.ones((2, 1, 8), dtype=bool)
    keep[0, :, :5] = False                      # sequence 0 is left-padded by 5
    out, lse = m.flash_attention(q, k, v, block_size=2, mask=keep)
    check(np.all(np.isfinite(out)), "out has nan/inf: a block where every key is masked "
          "leaves the running max at -inf; guard exp(-inf - (-inf))")
    want_out, want_lse = _naive(q, k, v, keep)
    close(out, want_out, what="out with left padding")
    close(lse, want_lse, what="lse with left padding")


def test_huge_scores(m):
    """stays finite and exact for scores in the thousands"""
    q, k, v = _qkv(6, scale=400.0)
    out, _ = m.flash_attention(q, k, v, block_size=3)
    close(out, _naive(q, k, v)[0], what="out with huge scores")
