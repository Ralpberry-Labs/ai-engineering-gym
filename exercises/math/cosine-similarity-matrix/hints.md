Normalize first, then multiply. The dot product of two unit vectors is their cosine.
---
Use `keepdims=True` when you sum along `axis`, so the norm broadcasts back against `x`. Then divide by `np.maximum(norm, eps)`: a zero vector becomes `0 / eps = 0`.
---
`b.T` reverses *all* axes, which scrambles batch dims on 3-D input. Use `np.swapaxes(bn, -1, -2)` so `an @ ...` gives `(..., n, m)`.
