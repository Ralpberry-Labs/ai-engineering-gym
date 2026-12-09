# k-nearest-neighbour classifier

k-NN has no training step. To label a query point, find the `k` training points closest to it and let them vote.
It is a strong baseline for anything that lives in an embedding space.

The work is all in the details:

- Computing distances from every query to every training point **at once**, with matrix ops.
- Making ties **deterministic**, so the same input always gives the same label.
- Optionally **weighting** each vote by $1/\text{distance}$, so closer neighbours count more.

## Task

Write in `solution.py`:

- `pairwise_sq_dists(A, B)`: `A` is `(m, d)`, `B` is `(n, d)`. Return the `(m, n)` matrix of squared
  Euclidean distances. Use $\lVert a\rVert^2 - 2a\cdot b + \lVert b\rVert^2$, and clip tiny negative
  values from rounding to 0.
- `knn_predict(X_train, y_train, X_query, k=3, weighted=False)` returns `(m,)` predicted labels.
  - `y_train` holds integer labels (any values, not necessarily `0..C-1`). Return labels from `y_train`.
  - Neighbours are the `k` smallest distances. If two training points are equally far, the one with the
    **lower index** comes first (use a stable sort).
  - `weighted=False`: each neighbour gives 1 vote.
  - `weighted=True`: each neighbour votes with weight $1/\text{dist}$ (plain distance, not squared).
    If any neighbour is at distance 0, only the distance-0 neighbours vote, with weight 1 each.
  - The label with the most votes wins. On a tie, return the **smallest** label.
  - Raise `ValueError` if `k < 1` or `k > len(X_train)`.

Do not modify the inputs.

## Example

```python
>>> X = np.array([[0.0], [1.0], [2.0], [10.0]]); y = np.array([5, 5, 9, 9])
>>> knn_predict(X, y, np.array([[0.4], [9.0]]), k=3)
array([5, 9])
>>> knn_predict(X, y, np.array([[1.5]]), k=2)       # one vote each: smallest label wins
array([5])
>>> Xw = np.array([[0.2], [1.0], [1.1]]); yw = np.array([0, 1, 1])
>>> knn_predict(Xw, yw, np.array([[0.0]]), k=3), knn_predict(Xw, yw, np.array([[0.0]]), k=3, weighted=True)
(array([1]), array([0]))
```

## Constraints

- NumPy only. No Python loop over training points.
- Must handle 500 queries against 2000 training points in well under a second.
