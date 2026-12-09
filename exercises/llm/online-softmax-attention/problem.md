# Online-softmax (FlashAttention-style) attention

Naive attention builds the full $(T, S)$ score matrix. At 128k tokens that is 16 billion numbers per head. FlashAttention never builds it. It walks over the keys in blocks and keeps three running quantities per query:

- $m$: the largest score seen so far,
- $\ell$: the sum of $e^{s_j - m}$ over keys seen so far,
- $a$: the sum of $e^{s_j - m} v_j$ over keys seen so far.

When a new block arrives with scores $s$, the max may grow to $m' = \max(m, \max_j s_j)$. Old totals were computed relative to $m$, so rescale them by $\alpha = e^{m - m'}$:

$$\ell' = \alpha\,\ell + \sum_j e^{s_j - m'}, \qquad a' = \alpha\,a + \sum_j e^{s_j - m'} v_j$$

At the end, the output is $a / \ell$ and the log-sum-exp is $m + \log \ell$. The result is **exactly** softmax attention, not an approximation.

## Task

Write `flash_attention(q, k, v, block_size, causal=False, mask=None)` in `solution.py`. Return `(out, lse)`.

- `q` is `(..., T, d)`, `k` is `(..., S, d)`, `v` is `(..., S, dv)`. Scale scores by $1/\sqrt{d}$.
- Process keys in blocks `[0:block_size]`, `[block_size:2*block_size]`, ... The last block may be shorter.
- `mask` is an optional bool array broadcastable to `(..., T, S)`, `True` = may attend. `causal=True` lets query `i` see key `j` if `j <= i + S - T`.
- `out` is `(..., T, dv)`. `lse` is `(..., T)`: $\log \sum_j e^{s_j}$ over the allowed scaled scores.
- A query that may attend nothing gets `out = 0` and `lse = -inf`. A block where every key is masked for some query must not create `nan`.

## Example

```python
out1, lse1 = flash_attention(q, k, v, block_size=1)
out2, lse2 = flash_attention(q, k, v, block_size=1000)
# out1 == out2 == naive attention, up to float rounding
```

## Constraints

- NumPy only. Loop over key blocks only; never compute the full $(T, S)$ score matrix at once.
- Must stay finite for scores in the thousands.
