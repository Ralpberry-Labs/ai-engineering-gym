# Cosine top-k search

Dense retrieval embeds the query and every chunk as vectors, then returns the
chunks whose vectors point in the most similar direction. Before any fancy
index, every vector database has this exact brute-force search as its ground truth.

$$\cos(q, x) = \frac{q \cdot x}{\lVert q \rVert\,\lVert x \rVert}$$

## Task

Write `top_k_cosine(query, matrix, k)` in `solution.py`.

- `query`: float array of shape `(D,)`.
- `matrix`: float array of shape `(N, D)`, one document embedding per row.
- Return a tuple `(indices, scores)`:
  - `indices`: integer array of row numbers of the `k` most similar rows.
  - `scores`: float array of their cosine similarities, same length.
- Sort by score, highest first. Break exact ties by the lower row index.
- If `k > N`, return all `N` rows. If `k == 0`, return two empty arrays.
- A zero vector (the query or a row) has cosine 0 with everything. Never return `nan`.
- Don't modify `query` or `matrix`.

## Example

```python
>>> q = np.array([1.0, 0.0])
>>> X = np.array([[0.0, 2.0], [3.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
>>> top_k_cosine(q, X, 2)
(array([1, 2]), array([1.        , 0.70710678]))
>>> top_k_cosine(q, X, 10)[0]
array([1, 2, 0, 3])          # rows 0 and 3 both score 0: lower index first
```

## Constraints

- NumPy only, no Python loop over rows: `N` can be 100,000.
- Result must not depend on how long the vectors are, only on their direction.
