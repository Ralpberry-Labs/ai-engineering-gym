For the norms, every one is "elementwise op, then reduce along `axis`": `np.abs` then `np.sum`, square then sum then `np.sqrt`, `np.abs` then `np.max`.
---
For pairwise distances, compute the squared norm of each row of `a` as an `(n, 1)` column and of each row of `b` as a `(1, m)` row. Broadcasting adds them into an `(n, m)` grid.
---
`d2 = a2 + b2 - 2 * (a @ b.T)`, then `np.sqrt(np.maximum(d2, 0))`. Without the clamp, a point compared with itself can give `sqrt(-1e-12) = nan`.
