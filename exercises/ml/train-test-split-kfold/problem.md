# Train/test split and stratified k-fold

Before you trust a score, you need to know the model never saw the rows it was scored on.
Two tools do that:

- A **train/test split** holds out a random fraction of rows.
- **k-fold cross-validation** splits the rows into `k` folds. Each fold is the validation set once, and the other `k-1` folds train the model. **Stratified** k-fold keeps the class mix of every fold close to the class mix of the whole dataset, which matters when one class is rare.

Both work on **indices**, so the same split can be applied to `X`, `y`, and any other per-row array.

## Task

Write in `solution.py`:

`train_test_split(n, test_size=0.25, seed=0)` returns `(train_idx, test_idx)`, two integer arrays.

- Shuffle `0..n-1` with `np.random.default_rng(seed)`. The same seed must give the same split.
- The test set has `ceil(test_size * n)` rows; train has the rest.
- Raise `ValueError` if `test_size` is not strictly between 0 and 1, or if either side would be empty.

`stratified_kfold(y, k=5, seed=0)` is a **generator** that yields `k` pairs `(train_idx, val_idx)`.

- `y` is a 1-D array of class labels (ints or strings).
- Every row is in exactly one validation fold. In each pair, train is every row not in `val`.
- For each class, its count in every validation fold differs by at most 1 from any other fold.
- Fold sizes differ by at most 1. A simple way that guarantees both: shuffle the rows of each class with one `default_rng(seed)`, concatenate the classes, and deal row `j` of that list into fold `j % k`.
- Return each index array sorted ascending.
- Raise `ValueError` if `k < 2` or `k > len(y)`.

## Example

```python
>>> tr, te = train_test_split(10, test_size=0.25, seed=0)
>>> len(tr), len(te)
(7, 3)
>>> y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1])
>>> for tr, va in stratified_kfold(y, k=3, seed=0):
...     print(np.bincount(y[va]))
[2 1]
[2 1]
[2 1]
```

## Constraints

- NumPy only. Use `np.random.default_rng(seed)`, never the global `np.random` state.
- Do not modify `y`.
