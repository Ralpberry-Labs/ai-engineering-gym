import numpy as np
from aigym.harness import check, close, same_shape, raises


def _full_causal(q, k, v):
    T = q.shape[2]
    s = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    s = np.where(np.tril(np.ones((T, T), dtype=bool)), s, -1e300)
    s = s - s.max(-1, keepdims=True)
    w = np.exp(s)
    return (w / w.sum(-1, keepdims=True)) @ v


def _seq(seed, B=2, H=3, T=7, d=4):
    r = np.random.default_rng(seed)
    return [r.normal(size=(B, H, T, d)) for _ in range(3)]


def _run_chunks(m, q, k, v, sizes, max_len=None):
    B, H, T, d = q.shape
    cache = m.KVCache(B, H, d, max_len or T)
    outs, s = [], 0
    for n in sizes:
        outs.append(m.decode_step(cache, q[:, :, s:s + n], k[:, :, s:s + n], v[:, :, s:s + n]))
        s += n
    return np.concatenate(outs, axis=2), cache


def test_append_and_get(m):
    """append grows the cache; get returns only the filled part"""
    c = m.KVCache(2, 3, 4, max_len=10)
    check(c.length == 0, f"a new cache should have length 0, got {c.length}")
    k, v = _seq(0, T=3)[:2]
    c.append(k, v)
    c.append(k[:, :, :1] + 1, v[:, :, :1] + 1)
    check(c.length == 4, f"after appending 3 then 1 positions, length should be 4, got {c.length}")
    keys, values = c.get()
    same_shape(keys, (2, 3, 4, 4), what="keys from get()")
    same_shape(values, (2, 3, 4, 4), what="values from get()")
    close(keys[:, :, :3], k, what="first 3 cached keys")
    close(values[:, :, 3:], v[:, :, :1] + 1, what="4th cached value")


def test_fill_to_capacity_then_overflow(m):
    """filling exactly max_len works; one more raises ValueError"""
    c = m.KVCache(1, 1, 2, max_len=3)
    k = np.ones((1, 1, 3, 2))
    c.append(k, k)
    check(c.length == 3, f"filling to max_len should work; length is {c.length}")
    raises(ValueError, c.append, k[:, :, :1], k[:, :, :1],
           msg="appending past max_len should raise ValueError")
    check(c.length == 3, "a failed append must not change length")


def test_cache_copies_inputs(m):
    """the cache keeps its own copy of appended keys"""
    c = m.KVCache(1, 2, 3, max_len=5)
    k, v = _seq(1, B=1, H=2, T=2, d=3)[:2]
    c.append(k, v)
    keep = k.copy()
    k[:] = 99.0
    close(c.get()[0], keep, what="cached keys after the caller overwrote its array")


def test_token_by_token_matches_full(m):
    """one token at a time equals full causal attention"""
    q, k, v = _seq(2)
    got, _ = _run_chunks(m, q, k, v, [1] * 7)
    same_shape(got, q.shape)
    close(got, _full_causal(q, k, v), what="token-by-token outputs (include the new token's own key)")


def test_prefill_then_decode(m):
    """prefill 4 tokens, then decode 3 one by one"""
    q, k, v = _seq(3)
    got, cache = _run_chunks(m, q, k, v, [4, 1, 1, 1], max_len=16)
    close(got, _full_causal(q, k, v), what="prefill + decode outputs (prefill needs a causal mask)")
    check(cache.length == 7, f"cache length should be 7, got {cache.length}")


def test_uneven_chunks(m):
    """chunks of 3, 2, 2 give the same answer"""
    q, k, v = _seq(4, B=1, H=2, T=7, d=8)
    got, _ = _run_chunks(m, q, k, v, [3, 2, 2], max_len=12)
    close(got, _full_causal(q, k, v), what="chunked prefill outputs")
