# Layer normalization

Transformers normalize with LayerNorm instead of batchnorm. LayerNorm normalizes each vector on its own, over its features, so it does not depend on the batch, works for any sequence length, and behaves the same in training and inference.

For an input of shape `(..., D)` (often `(batch, seq_len, d_model)`), every vector $x$ along the last axis is normalized:

$$\mu = \frac1D \sum_i x_i, \qquad \sigma^2 = \frac1D \sum_i (x_i - \mu)^2, \qquad \hat x_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}$$
$$\text{out}_i = \gamma_i \hat x_i + \beta_i$$

$\gamma$ and $\beta$ have shape `(D,)` and are shared by every position.

## Task

Write two functions in `solution.py`.

- `layernorm_forward(x, gamma, beta, eps=1e-5)` returns `(out, cache)`. `x` has shape `(..., D)` with any number of leading dimensions (1-D input is one vector). `out` has the shape of `x`.
- `layernorm_backward(dout, cache)` returns `(dx, dgamma, dbeta)`. `dx` has the shape of `x`. `dgamma` and `dbeta` have shape `(D,)`: sum over **all** leading dimensions, since $\gamma$ and $\beta$ are used at every position.

For the backward, with $g = \text{dout} \cdot \gamma$ and $r = 1/\sqrt{\sigma^2 + \epsilon}$, the gradient for each vector is

$$dx = r \left( g - \text{mean}(g) - \hat x \cdot \text{mean}(g \cdot \hat x) \right)$$

where the means are over the last axis. It is the batchnorm formula with the roles of the axes swapped.

A vector with all equal entries has $\sigma^2 = 0$. Thanks to $\epsilon$ inside the square root, its output is just $\beta$, with no `nan`.

## Example

```python
>>> x = np.array([[1.0, 2.0, 3.0, 4.0],
...               [5.0, 5.0, 5.0, 5.0]])
>>> out, cache = layernorm_forward(x, np.ones(4), np.zeros(4))
>>> out.round(4)
array([[-1.3416, -0.4472,  0.4472,  1.3416],
       [ 0.    ,  0.    ,  0.    ,  0.    ]])
```

## Constraints

- NumPy only, vectorized. Use `axis=-1, keepdims=True` so it works for any number of leading dimensions.
- `eps` goes inside the square root. Do not modify the inputs.
