# KV-cache decoding

An LLM generates one token at a time. Without a cache, step $n$ recomputes keys and values for all $n$ earlier tokens, so generating $N$ tokens costs $O(N^2)$ projections.

The fix is the **KV cache**. Keys and values of past tokens never change (causal attention means old tokens never look at new ones). So compute them once, store them, and at each step only:

1. compute q, k, v for the new token(s),
2. append the new k, v to the cache,
3. attend the new queries to every cached key.

The result must be **identical** to running full causal attention on the whole sequence. That is the contract every inference server relies on.

## Task

Write in `solution.py`:

- `class KVCache(batch, n_heads, head_dim, max_len)`
  - Preallocate key and value buffers of shape `(batch, n_heads, max_len, head_dim)`. Set `self.length = 0`.
  - `append(k, v)`: `k` and `v` are `(batch, n_heads, t, head_dim)`. Write them at positions `length .. length + t - 1` and add `t` to `length`. Store a copy, not a reference to the caller's array. If `length + t > max_len`, raise `ValueError` and change nothing.
  - `get()`: return `(keys, values)` for the filled positions only, each `(batch, n_heads, length, head_dim)`.
- `decode_step(cache, q, k, v)`: `q`, `k`, `v` are `(batch, n_heads, t, head_dim)` for the `t` newest tokens. Append `k`, `v`, then attend `q` to all cached keys. New token `i` may see every older position and new tokens `0..i`, never later ones. Return `(batch, n_heads, t, head_dim)`.

`t = 1` is normal generation. `t > 1` is a prefill: the whole prompt (or a chunk of it) in one call.

## Example

```python
cache = KVCache(batch=1, n_heads=2, head_dim=4, max_len=16)
out_prompt = decode_step(cache, q[:, :, :5], k[:, :, :5], v[:, :, :5])  # prefill 5 tokens
out_next = decode_step(cache, q[:, :, 5:6], k[:, :, 5:6], v[:, :, 5:6])  # 1 new token
# concatenate(out_prompt, out_next) == full causal attention over 6 tokens
cache.length  # 6
```

## Constraints

- NumPy only. Use the usual $1/\sqrt{d}$ scale.
- No loops over batch, heads or tokens inside `decode_step`.
