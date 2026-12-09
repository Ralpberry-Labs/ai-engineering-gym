# Logistic regression with L2

Logistic regression turns a linear score into a probability of class 1:

$$z = Xw + b, \qquad p = \sigma(z) = \frac{1}{1 + e^{-z}}$$

It is trained with binary cross-entropy (BCE) plus an L2 penalty on the weights:

$$L = \frac{1}{n}\sum_i \Big[-y_i \log p_i - (1-y_i)\log(1-p_i)\Big] + \frac{\lambda}{2}\lVert w\rVert^2$$

The bias is **not** penalised. Shrinking it would push every prediction toward 50%.

Never compute BCE as `log(p)`. When `p` rounds to exactly 0 or 1 you get `log(0) = -inf`.
Use the logit form instead, which is exact and stable:

$$-y\log p - (1-y)\log(1-p) = \log(1 + e^{z}) - y z$$

and `np.logaddexp(0, z)` computes $\log(1+e^z)$ without overflow. The gradients are

$$\frac{\partial L}{\partial w} = \frac{1}{n} X^\top (p - y) + \lambda w, \qquad \frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (p_i - y_i)$$

## Task

Write in `solution.py` (`X` is `(n, d)`, `y` is `(n,)` of 0/1, `w` is `(d,)`, `b` a float):

- `sigmoid(z)`: elementwise, same shape as `z`, no overflow warnings for `|z|` in the thousands.
- `loss_and_grad(X, y, w, b, l2=0.0)` returns `(loss, dw, db)`: float, `(d,)` array, float.
- `fit(X, y, lr=0.1, epochs=200, l2=0.0)`: full-batch gradient descent from `w = 0, b = 0`. Returns `(w, b)`.
- `predict_proba(X, w, b)`: probabilities of class 1, shape `(n,)`.
- `predict(X, w, b, threshold=0.5)`: integer labels, `1` where the **probability** is `>= threshold`, else `0`.

Do not modify the inputs.

## Example

```python
>>> sigmoid(np.array([-1000.0, 0.0, 1000.0]))
array([0. , 0.5, 1. ])
>>> X = np.array([[1.0], [-1.0]]); y = np.array([1.0, 0.0])
>>> loss_and_grad(X, y, np.zeros(1), 0.0)
(0.6931..., array([-0.5]), 0.0)
>>> loss_and_grad(np.array([[1000.0]]), np.array([0.0]), np.ones(1), 0.0)[0]
1000.0
```

## Constraints

- NumPy only.
- The loss must stay finite even when a logit is in the thousands.
