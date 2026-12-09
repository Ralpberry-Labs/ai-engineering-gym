Compute the residual vector `r = X @ w + b - y` once. The loss and both gradients are all simple reductions of `r`.
---
`dw = (2 / n) * X.T @ r` has shape `(d,)`; `db = (2 / n) * r.sum()` is a scalar. Averaging (the `1/n`) keeps the step size independent of dataset size.
---
In the loop, compute the loss and gradient first, append the loss, then update. For the closed form, `A = np.hstack([X, np.ones((n, 1))])`; the last entry of `lstsq(A, y)` is the bias.
