# Linear layer: forward and backward

The linear (fully connected) layer is the workhorse of deep learning. MLPs, the projections inside attention, and the final classifier head are all linear layers. Most of the compute in an LLM is spent in them.

For a batch of $N$ inputs with $D$ features, a layer with $H$ outputs computes

$$y = xW + b, \qquad x \in \mathbb{R}^{N \times D},\; W \in \mathbb{R}^{D \times H},\; b \in \mathbb{R}^{H}.$$

The bias is broadcast: the same $b$ is added to every row.

In the backward pass you receive `dout` $= \partial L / \partial y$ (shape `(N, H)`) from the layer above and return the gradients of the loss with respect to the layer's inputs and parameters.

## Task

Write two functions in `solution.py`:

- `linear_forward(x, W, b)` returns `y` with shape `(N, H)`.
- `linear_backward(dout, x, W)` returns a tuple `(dx, dW, db)`:
  - `dx` has the shape of `x`, `(N, D)`,
  - `dW` has the shape of `W`, `(D, H)`,
  - `db` has the shape of `b`, `(H,)`.

A useful rule: every gradient has the same shape as the thing it is the gradient of. Pick the matrix product (and transpose) that produces that shape. Because `b` was broadcast over the batch, its gradient is a **sum** over the batch.

All arrays are `float64`. Do not modify the inputs.

## Example

```python
>>> x = np.array([[1.0, 2.0]])            # N=1, D=2
>>> W = np.array([[1.0, 0.0, -1.0],
...               [2.0, 1.0,  0.5]])      # D=2, H=3
>>> b = np.array([0.5, 0.0, 0.0])
>>> linear_forward(x, W, b)
array([[5.5, 2. , 0. ]])
>>> dx, dW, db = linear_backward(np.ones((1, 3)), x, W)
>>> dx
array([[0. , 3.5]])
>>> db
array([1., 1., 1.])
```

## Constraints

- NumPy only, no Python loops over the batch.
- `N` may be 1. `D` and `H` are usually different, so shape mistakes will show up.
