# Conv2d forward with im2col

Convolutional layers slide a small filter over an image. Written as nested loops, a conv layer is far too slow in Python and still slow in C. Real libraries reshape the problem into one large matrix multiply, which hardware is very good at. The classic way to do that is **im2col**: copy every patch the filter will see into a row of a matrix.

Shapes use the NCHW layout (PyTorch's default):

- input `x`: `(N, C, H, W)`: batch, channels, height, width
- weights `w`: `(F, C, KH, KW)`: `F` filters, each covering all `C` channels
- bias `b`: `(F,)`
- output: `(N, F, Ho, Wo)` with
$$H_o = \left\lfloor \frac{H + 2P - K_H}{S} \right\rfloor + 1, \qquad W_o = \left\lfloor \frac{W + 2P - K_W}{S} \right\rfloor + 1$$
for stride $S$ and zero padding $P$ on every side.

Each output value is a **cross-correlation** (the kernel is *not* flipped):
$$\text{out}[n, f, i, j] = b_f + \sum_{c, u, v} x_p[n, c,\; iS + u,\; jS + v]\; w[f, c, u, v]$$
where $x_p$ is `x` padded with zeros.

## Task

Write two functions in `solution.py`.

- `im2col(x, KH, KW, stride=1, padding=0)` returns `cols` of shape `(N, Ho * Wo, C * KH * KW)`.
  - Row `i * Wo + j` of `cols[n]` is the patch for output position `(i, j)`, i.e. `x_p[n, :, i*S : i*S+KH, j*S : j*S+KW]` flattened in `(c, kh, kw)` order (C order, the same order `w[f].ravel()` uses).
- `conv2d_forward(x, w, b, stride=1, padding=0)` returns the output `(N, F, Ho, Wo)`. Use `im2col`, then a single matmul with `w.reshape(F, -1)`, then add `b` and reshape.

Do not modify the inputs.

## Example

```python
>>> x = np.arange(9.0).reshape(1, 1, 3, 3)
>>> w = np.array([[[[1.0, 0.0], [0.0, -1.0]]]])     # (1, 1, 2, 2)
>>> conv2d_forward(x, w, np.array([0.5]))
array([[[[-3.5, -3.5],
         [-3.5, -3.5]]]])
>>> im2col(x, 2, 2)[0, 0]          # the top-left 2x2 patch
array([0., 1., 3., 4.])
>>> conv2d_forward(x, w, np.array([0.5]), stride=2, padding=1).shape
(1, 1, 2, 2)
```

## Constraints

- NumPy only. Loops over the kernel offsets `KH * KW` are fine; no Python loops over `N`, `H` or `W` output positions.
- Pad with `np.pad` (zeros). `stride >= 1`, `padding >= 0`.
