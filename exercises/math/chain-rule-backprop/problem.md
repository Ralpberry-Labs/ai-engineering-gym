# Backprop by hand through a tanh layer

Autograd frameworks build the backward pass for you, but you still need to read
and write one: for custom layers, fused kernels, and debugging. This exercise is
one dense layer, a tanh, and a mean-squared activation loss:

$$z = xW + b, \qquad a = \tanh(z), \qquad L = \frac{1}{NH}\sum_{n,h} a_{nh}^2$$

with $x \in \mathbb{R}^{N \times D}$, $W \in \mathbb{R}^{D \times H}$, $b \in \mathbb{R}^{H}$.

The chain rule runs the graph backwards, one local derivative at a time:

$$\frac{\partial L}{\partial a} = \frac{2a}{NH}, \quad \frac{\partial L}{\partial z} = \frac{\partial L}{\partial a} \odot (1 - a^2)$$

then on to $W$, $b$ and $x$.

## Task

Write two functions:

- `forward(x, W, b)` returns `(loss, cache)`. `loss` is a Python float. `cache` is anything you need for the backward pass.
- `backward(cache)` returns `(dx, dW, db)`, the gradients of `loss` with shapes `(N, D)`, `(D, H)` and `(H,)`.

Do not change the input arrays.

## Example

```python
>>> x = np.array([[1.0, 0.0]])
>>> W = np.array([[0.5], [2.0]])
>>> b = np.array([0.0])
>>> loss, cache = forward(x, W, b)
>>> round(loss, 6)                     # tanh(0.5) ** 2
0.213552
>>> dx, dW, db = backward(cache)
>>> db                                 # 2 a (1 - a^2), a = tanh(0.5)
array([0.72686198])
>>> dx
array([[0.36343099, 1.45372396]])
```

## Constraints

- NumPy only. No autograd libraries.
- No loops over examples; use matrix products.
- `b` is broadcast over the batch in the forward pass, so its gradient must sum over the batch.
