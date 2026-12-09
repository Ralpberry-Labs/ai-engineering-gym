# Grouped-query attention (GQA)

In multi-head attention every query head has its own key and value head. During generation the KV cache stores all of them, and for long contexts that cache is bigger than the model.

**Grouped-query attention** keeps many query heads but only a few key/value heads. Query heads are split into equal groups, and each group shares one kv head:

- $H_q$ query heads, $H_{kv}$ kv heads, $H_q$ a multiple of $H_{kv}$.
- Group size $g = H_q / H_{kv}$. Query head $h$ uses kv head $\lfloor h / g \rfloor$.
- $H_{kv} = H_q$ is ordinary multi-head attention (MHA). $H_{kv} = 1$ is multi-query attention (MQA).

Llama 3 8B uses 32 query heads and 8 kv heads, so its cache is 4 times smaller than with MHA.

## Task

Write in `solution.py`:

- `repeat_kv(x, n_rep)`: `x` is `(B, H_kv, S, d)`. Return `(B, H_kv * n_rep, S, d)` where each kv head appears `n_rep` times in a row: heads `[a, b]` become `[a, a, b, b]`.
- `grouped_query_attention(q, k, v, causal=False)`: `q` is `(B, H_q, T, d)`, `k` and `v` are `(B, H_kv, S, d)`. Return `(B, H_q, T, d)`.
  - Raise `ValueError` if `H_q` is not a multiple of `H_kv`.
  - Scale scores by $1/\sqrt{d}$.
  - `causal=True`: query `i` may see key `j` if `j <= i + S - T` (aligned to the last key, as in the KV-cache exercise).

## Example

```python
>>> x = np.array([10.0, 20.0]).reshape(1, 2, 1, 1)   # 2 kv heads
>>> repeat_kv(x, 2).ravel()                          # for 4 query heads
array([10., 10., 20., 20.])
```

## Constraints

- NumPy only. No Python loop over heads.
- Do not modify the inputs.
