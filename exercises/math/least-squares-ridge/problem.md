# Least squares and ridge regression

Linear regression fits $y \approx A w$. Put a column of ones in front of the
features, $A = [\mathbf{1}, X]$, so $w_0$ is the intercept. Ridge regression adds a
penalty that shrinks the weights, which keeps the fit stable when features are
noisy or correlated:

$$\min_w \ \|A w - y\|^2 + \lambda \sum_{j \ge 1} w_j^2$$

The intercept $w_0$ is **not** penalized: shrinking it would pull every prediction
toward 0 instead of toward the mean of $y$. Setting the gradient to zero gives the
normal equations

$$(A^\top A + \lambda P)\, w = A^\top y, \qquad P = \mathrm{diag}(0, 1, 1, \dots, 1)$$

## Task

Write two functions:

- `ridge_fit(X, y, lam=0.0)`: `X` has shape `(n, d)`. `y` has shape `(n,)`, or `(n, t)` for `t` targets fitted at once. Return `w` with shape `(d + 1,)` or `(d + 1, t)`, where `w[0]` is the intercept. Solve the normal equations with `np.linalg.solve`.
- `ridge_predict(X, w)`: return `w[0] + X @ w[1:]`, shape `(n,)` or `(n, t)`.

You may assume $A^\top A + \lambda P$ is invertible. Do not change the inputs.

## Example

```python
>>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
>>> y = 1.0 + 2.0 * X[:, 0]
>>> ridge_fit(X, y)                  # exact fit: intercept 1, slope 2
array([1., 2.])
>>> ridge_fit(X, y, lam=5.0)         # slope shrinks, intercept follows the mean
array([2.5, 1. ])
>>> ridge_predict(np.array([[10.0]]), ridge_fit(X, y))
array([21.])
```

## Constraints

- NumPy only. Use `np.linalg.solve`; **never** `np.linalg.inv` (the checks will notice).
- Do not use `np.linalg.lstsq` for the fit.
