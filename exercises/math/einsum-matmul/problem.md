# Tensor contractions with einsum

`np.einsum` describes a tensor operation by naming every axis with a letter.
Letters that appear in the inputs but not in the output are summed over. Letters
that appear in the output are kept. So `"ij,jk->ik"` is matrix multiply:

$$C_{ik} = \sum_j A_{ij} B_{jk}$$

Model code is full of these: attention scores, batched projections, bilinear
layers. One einsum string is often clearer than a chain of `reshape`, `transpose`
and `@`, and it documents the shapes as it goes.

## Task

Write each function with a **single `np.einsum` call**:

| function | inputs | output |
|---|---|---|
| `batched_matmul(a, b)` | `(B, n, k)`, `(B, k, m)` | `(B, n, m)`, a matrix product per batch item |
| `batched_outer(u, v)` | `(B, n)`, `(B, m)` | `(B, n, m)`, `out[b, i, j] = u[b, i] * v[b, j]` |
| `bilinear(x, W, y)` | `(B, n)`, `(n, m)`, `(B, m)` | `(B,)`, `out[b] = x[b] @ W @ y[b]` |
| `batched_trace(a)` | `(B, n, n)` | `(B,)`, the sum of each diagonal |
| `attention_scores(q, k)` | `(B, H, T, D)`, `(B, H, S, D)` | `(B, H, T, S)`, dot product of each query with each key over `D` |

`B` is the batch, `H` the attention heads, `T` the query positions, `S` the key positions.
`T` and `S` can differ (cross-attention, or decoding with a KV cache).

## Example

```python
>>> a = np.arange(8.0).reshape(2, 2, 2)
>>> batched_trace(a)
array([ 3., 11.])
>>> batched_outer(np.array([[1.0, 2.0]]), np.array([[3.0, 4.0, 5.0]]))
array([[[ 3.,  4.,  5.],
        [ 6.,  8., 10.]]])
>>> bilinear(np.array([[1.0, 2.0]]), np.eye(2), np.array([[3.0, 4.0]]))
array([11.])
```

## Constraints

- NumPy only. One `np.einsum` call per function, no Python loops.
- Do not scale attention scores by $1/\sqrt{D}$ here; return the raw dot products.
