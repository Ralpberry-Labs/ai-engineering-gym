# Linear regression by gradient descent

Linear regression predicts $\hat y = Xw + b$. We train it by minimising mean squared error:

$$L(w, b) = \frac{1}{n}\sum_{i=1}^{n} (x_i^\top w + b - y_i)^2$$

With residuals $r = Xw + b - y$, the gradients are

$$\frac{\partial L}{\partial w} = \frac{2}{n} X^\top r, \qquad \frac{\partial L}{\partial b} = \frac{2}{n}\sum_i r_i$$

Gradient descent repeats $w \leftarrow w - \eta\,\partial L/\partial w$ and $b \leftarrow b - \eta\,\partial L/\partial b$.
For linear regression there is also an exact answer (least squares). Comparing the two is how you test a training loop.

## Task

Write three functions in `solution.py`. `X` has shape `(n, d)`, `y` has shape `(n,)`.

- `mse_loss_and_grad(X, y, w, b)` returns `(loss, dw, db)`: a float, an array of shape `(d,)`, and a float.
- `fit_linear_gd(X, y, lr=0.1, epochs=100)` starts from `w = 0`, `b = 0` and runs `epochs` full-batch updates. It returns `(w, b, losses)`. `losses` is a list of length `epochs`; `losses[t]` is the loss **before** update `t`. So `losses[0]` is the loss at zero weights.
- `closed_form(X, y)` returns the exact least-squares `(w, b)`. Add a column of ones for the bias and use `np.linalg.lstsq`.

Do not modify `X` or `y`.

## Example

```python
>>> X = np.array([[1.0], [2.0], [3.0]]); y = np.array([3.0, 5.0, 7.0])   # y = 2x + 1
>>> mse_loss_and_grad(X, y, np.zeros(1), 0.0)
(27.666..., array([-22.666...]), -10.0)
>>> w, b, losses = fit_linear_gd(X, y, lr=0.05, epochs=3000)
>>> w, b        # close to closed_form(X, y) == (array([2.]), 1.0)
(array([2.]), 1.0)
>>> losses[0]
27.666...
```

## Constraints

- NumPy only. Vectorize: no Python loop over samples.
- `closed_form` must handle `d > 1` and data that is not centred.
