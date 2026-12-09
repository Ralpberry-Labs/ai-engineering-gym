import numpy as np
from aigym.harness import check, close, same_shape, raises, unchanged


def _attn(q, k, v, allowed=None):
    s = q @ k.T / np.sqrt(q.shape[-1])
    if allowed is not None:
        s = np.where(allowed, s, -1e300)
    s = s - s.max(-1, keepdims=True)
    w = np.exp(s)
    return (w / w.sum(-1, keepdims=True)) @ v


def _loop_gqa(q, k, v, allowed=None):
    B, Hq, T, d = q.shape
    g = Hq // k.shape[1]
    out = np.zeros_like(q)
    for b in range(B):
        for h in range(Hq):
            out[b, h] = _attn(q[b, h], k[b, h // g], v[b, h // g], allowed)
    return out


def _qkv(seed, B=2, Hq=8, Hkv=2, T=5, S=5, d=4):
    r = np.random.default_rng(seed)
    return r.normal(size=(B, Hq, T, d)), r.normal(size=(B, Hkv, S, d)), r.normal(size=(B, Hkv, S, d))


def test_repeat_kv_layout(m):
    """repeat_kv repeats each head in place: [a, b] -> [a, a, b, b]"""
    x = np.array([10.0, 20.0]).reshape(1, 2, 1, 1)
    got = m.repeat_kv(x, 2)
    same_shape(got, (1, 4, 1, 1), what="repeat_kv((1, 2, 1, 1), 2)")
    close(got.ravel(), np.array([10.0, 10.0, 20.0, 20.0]),
          what="head order (query heads 0,1 share kv head 0; 2,3 share kv head 1)")
    y = np.random.default_rng(0).normal(size=(2, 3, 4, 5))
    close(m.repeat_kv(y, 1), y, what="repeat_kv(x, 1)")


def test_gqa_matches_loop(m):
    """8 query heads sharing 2 kv heads match a per-head loop"""
    q, k, v = _qkv(1)
    got = unchanged(m.grouped_query_attention, q, k, v, what="q/k/v")
    same_shape(got, q.shape)
    close(got, _loop_gqa(q, k, v), what="GQA output")


def test_mha_special_case(m):
    """n_kv_heads == n_heads is ordinary multi-head attention"""
    q, k, v = _qkv(2, Hq=4, Hkv=4)
    close(m.grouped_query_attention(q, k, v), _loop_gqa(q, k, v), what="output with 4 q heads, 4 kv heads")


def test_mqa_special_case(m):
    """n_kv_heads == 1 is multi-query attention: every head reads the same k, v"""
    q, k, v = _qkv(3, Hq=6, Hkv=1)
    got = m.grouped_query_attention(q, k, v)
    close(got, _loop_gqa(q, k, v), what="MQA output")
    q_same = np.repeat(q[:, :1], 6, axis=1)
    out = m.grouped_query_attention(q_same, k, v)
    close(out, np.repeat(out[:, :1], 6, axis=1), what="identical queries in MQA give identical heads")


def test_causal_decode_shape(m):
    """causal GQA with 2 new queries over 6 cached keys"""
    q, k, v = _qkv(4, Hq=4, Hkv=2, T=2, S=6)
    allowed = np.array([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=bool)
    close(m.grouped_query_attention(q, k, v, causal=True), _loop_gqa(q, k, v, allowed),
          what="causal GQA output (query i sees keys j <= i + S - T)")


def test_bad_head_counts(m):
    """n_heads not a multiple of n_kv_heads raises ValueError"""
    q, k, v = _qkv(5, Hq=6, Hkv=4)
    raises(ValueError, m.grouped_query_attention, q, k, v,
           msg="6 query heads cannot share 4 kv heads: raise ValueError")
