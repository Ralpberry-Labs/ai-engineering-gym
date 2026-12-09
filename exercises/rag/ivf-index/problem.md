# IVF vector index

Brute-force search compares the query with every vector. At 100 million
vectors that's too slow. An inverted-file index (IVF, as in FAISS
`IndexIVFFlat`) splits the vectors into buckets around $C$ centroids. A query
only scans the `nprobe` buckets whose centroids are closest. Fewer buckets is
faster; more buckets finds more of the true neighbours. With every bucket
probed, it's exact.

The centroids are given (in production they come from k-means on a sample).

## Task

Write a class `IVFIndex` in `solution.py`.

- `IVFIndex(centroids)`: `centroids` is a float array `(C, D)`. Keep your own copy.
- `add(vectors)`: `vectors` is `(N, D)`. Give each vector the next integer id (ids start at 0
  and keep counting across calls to `add`). Put it in the list of its nearest centroid by
  Euclidean (L2) distance; ties go to the lower centroid index. Return the new ids as an
  `int64` array of shape `(N,)`.
- `list_ids(c)`: the ids stored in list `c`, as an `int64` array, in the order they were added.
- `search(queries, k, nprobe=1)`: `queries` is `(Q, D)`. For each query:
  1. Pick the `nprobe` centroids nearest to the query by L2 distance (ties: lower centroid index).
     If `nprobe > C`, probe all lists. Raise `ValueError` if `nprobe < 1`.
  2. Score every vector in those lists by **inner product** with the query.
  3. Keep the `k` best, highest score first, ties by lower id.

  Return `(ids, scores)`: an `int64` array and a float array, both of shape `(Q, k)`.
  If fewer than `k` vectors were scanned, fill the remaining slots with id `-1` and score `-inf`.

Don't modify the arrays you are given.

## Example

```python
>>> index = IVFIndex(np.array([[0.0, 0.0], [10.0, 0.0]]))
>>> index.add(np.array([[1.0, 0.0], [9.0, 1.0], [0.0, 2.0], [11.0, -1.0]]))
array([0, 1, 2, 3])
>>> index.list_ids(0), index.list_ids(1)
(array([0, 2]), array([1, 3]))
>>> index.search(np.array([[10.0, 0.0]]), k=3, nprobe=1)
(array([[ 3,  1, -1]]), array([[110.,  90., -inf]]))
```

The query is nearest to centroid 1, so only ids 1 and 3 are scanned; the third slot is padding.

## Constraints

- NumPy only. Compute query-to-centroid distances for the whole batch at once.
- With `nprobe >= C` the result must equal brute-force top-k by inner product.
