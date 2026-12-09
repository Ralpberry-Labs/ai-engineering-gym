# k-means with k-means++

k-means splits `n` points into `k` clusters. It alternates two steps (Lloyd's algorithm):

1. **Assign** each point to its nearest center (squared Euclidean distance).
2. **Update** each center to the mean of the points assigned to it.

It minimises the **inertia**, the sum of squared distances from each point to its center:
$$J = \sum_i \lVert x_i - c_{\ell_i}\rVert^2$$

The result depends heavily on the starting centers. **k-means++** spreads them out: the first center is
a random point, and each next center is a point drawn with probability proportional to $D(x)^2$, its
squared distance to the nearest center chosen so far.

## Task

Write in `solution.py` (`X` is a float array `(n, d)`, `centers` is `(k, d)`):

- `kmeans_plus_plus_init(X, k, rng)` returns `(k, d)` starting centers, all rows of `X`. `rng` is a
  `np.random.Generator`. Pick the first with `rng.integers(n)`, and each next one with
  `rng.choice(n, p=D2 / D2.sum())`.
- `assign(X, centers)` returns int labels `(n,)`: the index of the nearest center. Ties go to the lowest
  index. Compute all `n * k` distances at once, without a Python loop over points.
- `update(X, labels, centers)` returns new `(k, d)` centers: the mean of each cluster. A cluster with no
  points **keeps its previous center** from `centers`.
- `inertia(X, centers, labels)` returns the float objective $J$.
- `kmeans(X, k, seed=0, max_iter=100, tol=1e-6)` runs the whole thing and returns
  `(centers, labels, inertia, n_iter)`:
  - init with `kmeans_plus_plus_init(X, k, np.random.default_rng(seed))`;
  - each iteration does one assign and one update; `n_iter` counts iterations;
  - stop when every center moved by at most `tol` (Euclidean distance), or after `max_iter` iterations;
  - the returned `labels` must be the assignment to the **returned** centers.

Do not modify `X` or `centers`.

## Example

```python
>>> X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0], [10.0, 1.0]])
>>> assign(X, np.array([[1.0, 0.0], [9.0, 0.0]]))
array([0, 0, 1, 1])
>>> update(X, np.array([0, 0, 1, 1]), np.zeros((3, 2)))   # cluster 2 is empty: keeps (0, 0)
array([[ 0. ,  0.5],
       [10. ,  0.5],
       [ 0. ,  0. ]])
>>> centers, labels, J, n_iter = kmeans(X, 2, seed=0)
>>> J
1.0
```

## Constraints

- NumPy only.
- `assign` must handle `n = 2000`, `k = 20` quickly. Use $\lVert x\rVert^2 - 2x\cdot c + \lVert c\rVert^2$ or broadcasting.
