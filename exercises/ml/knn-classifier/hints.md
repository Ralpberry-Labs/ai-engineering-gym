`pairwise_sq_dists`: `(A**2).sum(1)[:, None] - 2 * A @ B.T + (B**2).sum(1)[None, :]`, then `np.maximum(..., 0)`. Then `np.argsort(d2, axis=1, kind="stable")[:, :k]` gives the neighbour indices.
---
Map labels to columns with `classes, idx = np.unique(y_train, return_inverse=True)`. Build an `(m, C)` score matrix and add each neighbour's weight to its class column (`np.add.at` does this without a loop).
---
Because `classes` is sorted, `np.argmax(scores, axis=1)` picks the smallest label on a tie. For weights, handle the zero-distance rows first: if a row has any exact match, use weight 1 for exact matches and 0 for the rest.
