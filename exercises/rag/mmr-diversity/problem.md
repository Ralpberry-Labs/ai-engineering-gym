# Maximal marginal relevance

Top-k retrieval often returns five near-copies of the same paragraph: the
same FAQ answer pasted on three pages, or overlapping chunks. They fill the
LLM's context and add nothing. Maximal marginal relevance (MMR) picks results
one at a time, trading relevance to the query against similarity to what is
already picked.

With cosine similarity $\text{sim}$, query $q$, already selected set $S$ and
trade-off $\lambda \in [0, 1]$, the next pick is the unselected document $d$ maximizing

$$\lambda\,\text{sim}(q, d) \;-\; (1 - \lambda)\,\max_{s \in S} \text{sim}(d, s)$$

## Task

Write `mmr(query, docs, k, lambda_=0.5)` in `solution.py`.

- `query`: float array `(D,)`. `docs`: float array `(N, D)`, one embedding per row.
- Return a Python list of `min(k, N)` distinct row indices (ints), in the order they were picked.
- The first pick is always the most relevant document (highest $\text{sim}(q, d)$).
- Every later pick uses the formula above. A selected document is never picked again.
- Break exact ties by the lower row index.
- Use cosine similarity. A zero vector has similarity 0 with everything. No `nan`.
- `lambda_ = 1` is plain top-k by relevance. `lambda_ = 0` only cares about being different.
- `k <= 0` returns `[]`. Don't modify the inputs.

## Example

```python
>>> q = np.array([1.0, 0.6])
>>> docs = np.array([[1.0, 0.10],    # relevant
...                  [1.0, 0.12],    # near-duplicate of row 0, slightly more relevant
...                  [0.1, 1.00]])   # less relevant, but different
>>> mmr(q, docs, 3, lambda_=1.0)
[1, 0, 2]
>>> mmr(q, docs, 3, lambda_=0.5)
[1, 2, 0]                            # the near-duplicate drops to last
```

## Constraints

- NumPy only. Compute the doc-doc similarities with matrix products, not a Python double loop.
- `N` up to a few thousand, `k` up to 50.
