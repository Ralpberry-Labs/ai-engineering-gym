# Vector norms and pairwise distances

A norm measures how big a vector is. Three show up everywhere in ML:

$$\|x\|_1 = \sum_i |x_i| \qquad \|x\|_2 = \sqrt{\sum_i x_i^2} \qquad \|x\|_\infty = \max_i |x_i|$$

Nearest-neighbour search, k-means, RBF kernels and contrastive losses all need the
distance between *every* pair of points from two sets. A double Python loop over
10k x 10k points is far too slow. The fast way expands the square:

$$\|a - b\|^2 = \|a\|^2 + \|b\|^2 - 2\,a \cdot b$$

The cross term for all pairs is one matrix multiply, `a @ b.T`.

## Task

Write four functions:

- `l1_norm(x, axis=-1)`, `l2_norm(x, axis=-1)`, `linf_norm(x, axis=-1)`: reduce `axis` of an array of any shape. The output has that axis removed.
- `pairwise_distances(a, b)`: `a` has shape `(n, d)`, `b` has shape `(m, d)`. Return the `(n, m)` matrix with `out[i, j]` = Euclidean distance between `a[i]` and `b[j]`.

In floating point, the expansion can give a tiny *negative* squared distance when two
points are equal or almost equal. `sqrt` of that is `nan`. Clamp squared distances
at 0 before the square root. Distances must never be `nan`.

Do not change the input arrays.

## Example

```python
>>> x = np.array([[3.0, -4.0], [-1.0, 0.5]])
>>> l1_norm(x), l2_norm(x), linf_norm(x)
(array([7. , 1.5]), array([5.        , 1.11803399]), array([4., 1.]))
>>> a = np.array([[0.0, 0.0], [3.0, 4.0]])
>>> b = np.array([[0.0, 0.0], [3.0, 0.0]])
>>> pairwise_distances(a, b)
array([[0., 3.],
       [5., 4.]])
```

## Constraints

- NumPy only. Do not use `np.linalg.norm` or `scipy.spatial`.
- No Python loops over points. Use broadcasting and one matrix multiply.
- `pairwise_distances` must handle `n != m`.
