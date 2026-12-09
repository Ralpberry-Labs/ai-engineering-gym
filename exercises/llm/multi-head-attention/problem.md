# Multi-head attention

One attention head can only look for one kind of relation at a time. Multi-head attention runs several smaller heads side by side. One head can track the previous word while another tracks the subject of the sentence.

For input $x$ of shape $(B, T, D)$ and $H$ heads with $d_h = D / H$:

1. Project: $Q = xW_q$, $K = xW_k$, $V = xW_v$, each $(B, T, D)$.
2. **Split heads**: view each as $(B, H, T, d_h)$. Head $h$ owns features $h\,d_h$ to $(h+1)\,d_h - 1$.
3. Attend in every head at once, scaling scores by $\sqrt{d_h}$ (the head size, not $D$).
4. **Merge heads** back to $(B, T, D)$ and project with $W_o$.

## Task

Write three functions in `solution.py`:

- `split_heads(x, n_heads)`: `(B, T, D)` to `(B, n_heads, T, D // n_heads)`. Raise `ValueError` if `D % n_heads != 0`.
- `merge_heads(x)`: `(B, H, T, dh)` to `(B, T, H * dh)`. It must undo `split_heads` exactly.
- `multi_head_attention(x, w_q, w_k, w_v, w_o, n_heads, mask=None, causal=False)`: all weights are `(D, D)`, no biases. `mask` and `causal` mean the same as in the attention exercise (bool mask broadcastable to `(B, H, T, T)`, `True` = may attend). Return `(B, T, D)`.

You need an attention function inside your file. Reuse your code from the previous exercise.

## Example

```python
>>> x = np.arange(12.0).reshape(1, 2, 6)     # 2 tokens, D = 6
>>> split_heads(x, 2)                         # 2 heads of size 3
array([[[[ 0.,  1.,  2.],
         [ 6.,  7.,  8.]],

        [[ 3.,  4.,  5.],
         [ 9., 10., 11.]]]])
```

Head 0 holds features 0..2 of both tokens; head 1 holds features 3..5.

## Constraints

- NumPy only. No Python loop over heads or batch.
