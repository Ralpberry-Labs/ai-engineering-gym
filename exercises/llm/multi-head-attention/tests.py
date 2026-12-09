import numpy as np
from aigym.harness import check, close, same_shape, raises


def _softmax(s):
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


def _loop_mha(x, wq, wk, wv, wo, H, allowed=None):
    B, T, D = x.shape
    dh = D // H
    out = np.zeros((B, T, D))
    for b in range(B):
        heads = []
        for h in range(H):
            cols = slice(h * dh, (h + 1) * dh)
            q, k, v = x[b] @ wq[:, cols], x[b] @ wk[:, cols], x[b] @ wv[:, cols]
            s = q @ k.T / np.sqrt(dh)
            if allowed is not None:
                s = np.where(allowed[b], s, -1e300)
            heads.append(_softmax(s) @ v)
        out[b] = np.concatenate(heads, axis=-1) @ wo
    return out


def _setup(seed, B=2, T=5, D=12):
    r = np.random.default_rng(seed)
    x = r.normal(size=(B, T, D))
    W = [r.normal(size=(D, D)) / np.sqrt(D) for _ in range(4)]
    return x, W


def test_split_heads_layout(m):
    """split_heads gives head h the features h*dh:(h+1)*dh"""
    x = np.arange(12.0).reshape(1, 2, 6)
    got = m.split_heads(x, 2)
    same_shape(got, (1, 2, 2, 3), what="split_heads((1, 2, 6), 2)")
    want = np.array([[[[0, 1, 2], [6, 7, 8]], [[3, 4, 5], [9, 10, 11]]]], dtype=float)
    close(got, want, what="split_heads layout (reshape to (B, T, H, dh), then move H forward)")


def test_merge_inverts_split(m):
    """merge_heads(split_heads(x)) == x"""
    x = np.random.default_rng(0).normal(size=(3, 4, 8))
    back = m.merge_heads(m.split_heads(x, 4))
    same_shape(back, x.shape, what="merge_heads output")
    close(back, x, what="merge_heads(split_heads(x))")


def test_single_head(m):
    """with one head it is plain attention plus the output projection"""
    x, W = _setup(1, D=6)
    got = m.multi_head_attention(x, *W, n_heads=1)
    close(got, _loop_mha(x, *W, 1), what="output with n_heads=1")


def test_matches_per_head_loop(m):
    """matches a per-head loop for B=2, T=5, D=12, 3 heads"""
    x, W = _setup(2)
    got = m.multi_head_attention(x, *W, n_heads=3)
    same_shape(got, (2, 5, 12))
    close(got, _loop_mha(x, *W, 3), what="output (scale by sqrt(head_dim), not sqrt(D))")


def test_causal_never_sees_future(m):
    """with causal=True, changing later tokens never changes earlier outputs"""
    x, W = _setup(3, T=6)
    y1 = m.multi_head_attention(x, *W, n_heads=4, causal=True)
    x2 = x.copy()
    x2[:, 3:] += 5.0
    y2 = m.multi_head_attention(x2, *W, n_heads=4, causal=True)
    close(y2[:, :3], y1[:, :3], what="outputs at positions 0..2 after editing positions 3..5")
    tri = np.tril(np.ones((6, 6), dtype=bool))
    close(y1, _loop_mha(x, *W, 4, allowed=np.stack([tri, tri])), what="causal output")


def test_padding_mask(m):
    """a (B, 1, 1, T) padding mask matches the loop reference"""
    x, W = _setup(4)
    keep = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=bool)
    got = m.multi_head_attention(x, *W, n_heads=3, mask=keep[:, None, None, :])
    allowed = np.broadcast_to(keep[:, None, :], (2, 5, 5))
    close(got, _loop_mha(x, *W, 3, allowed=allowed), what="output with padding mask")


def test_bad_head_count(m):
    """d_model not divisible by n_heads raises ValueError"""
    x, W = _setup(5, D=10)
    raises(ValueError, m.multi_head_attention, x, *W, n_heads=3,
           msg="D=10 with 3 heads should raise ValueError")
