# Cosine similarity matrix

Embedding models turn text, images and users into vectors. Retrieval, deduplication,
clustering and CLIP-style contrastive training all compare them with cosine similarity:

$$\cos(a, b) = \frac{a \cdot b}{\|a\|_2\,\|b\|_2}$$

It ignores length and keeps only direction, so it lies in $[-1, 1]$.
Production code first normalizes every vector to unit length, then one matrix
multiply gives every pair at once.

## Task

Write two functions:

- `normalize(x, axis=-1, eps=1e-12)`: divide each vector along `axis` by its L2 norm. Same shape as `x`. Divide by `max(norm, eps)`, so an all-zero vector stays all zeros instead of becoming `nan`.
- `cosine_similarity(a, b, eps=1e-12)`: `a` has shape `(..., n, d)` and `b` has shape `(..., m, d)` with the same leading batch dims (possibly none). Return `(..., n, m)` where `out[..., i, j]` is the cosine similarity of `a[..., i, :]` and `b[..., j, :]`. Any pair involving a zero vector gives `0`.

Do not change the input arrays.

## Example

```python
>>> normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
array([[0.6, 0.8],
       [0. , 0. ]])
>>> a = np.array([[1.0, 0.0], [1.0, 1.0]])
>>> b = np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, 0.0]])
>>> cosine_similarity(a, b)
array([[ 1.        ,  0.        , -1.        ],
       [ 0.70710678,  0.70710678, -0.70710678]])
```

## Constraints

- NumPy only. No loops over vectors.
- Must work with zero, one or more leading batch dims.
