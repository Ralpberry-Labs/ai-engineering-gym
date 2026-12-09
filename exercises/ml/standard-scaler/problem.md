# StandardScaler without leakage

Most models train better when every feature has mean 0 and standard deviation 1.
A standard scaler learns one mean and one std per column, then applies

$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

The catch: $\mu$ and $\sigma$ must come from the **training set only**. Validation, test and
live traffic are scaled with those frozen numbers. If you recompute them on test data, your
offline score lies to you. That is called data leakage.

## Task

Write a class `StandardScaler` in `solution.py`:

- `fit(X)`: `X` has shape `(n, d)`. Store `self.mean_` and `self.scale_`, both shape `(d,)`. `scale_` is the **population** std (`ddof=0`). A column with std 0 gets `scale_ = 1.0`, so it maps to all zeros instead of `nan`. Return `self`.
- `transform(X)`: scale any `(m, d)` array with the stored statistics. Return a new float array.
- `inverse_transform(Z)`: undo `transform`, so `inverse_transform(transform(X))` gives `X` back.
- `fit_transform(X)`: `fit(X)` then `transform(X)`.

Never modify the caller's array.

## Example

```python
>>> sc = StandardScaler().fit(np.array([[1.0, 5.0], [3.0, 5.0]]))
>>> sc.mean_, sc.scale_
(array([2., 5.]), array([1., 1.]))
>>> sc.transform(np.array([[5.0, 7.0]]))
array([[3., 2.]])
```

The second column is constant in training, so its std is 0 and its `scale_` becomes 1.

## Constraints

- NumPy only.
- Integer input is allowed; outputs are float.
- `transform` must not change `mean_` or `scale_`.
