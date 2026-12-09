# Inverted dropout

Dropout is a regularizer: during training, each activation is set to zero with probability $p$, so the network cannot rely on any single unit. At inference time nothing is dropped.

That creates a scale problem. If 30% of units are zeroed in training, the next layer sees inputs about 30% smaller than at inference. **Inverted dropout** fixes it during training: the surviving units are divided by $1 - p$, so the expected value of every activation is the same in both modes and eval mode is a plain identity.

$$\text{out} = x \odot \text{mask}, \qquad \text{mask}_i = \begin{cases} \frac{1}{1-p} & \text{with probability } 1-p \\ 0 & \text{with probability } p \end{cases}$$

## Task

Write two functions in `solution.py`.

- `dropout_forward(x, p, rng, train=True)` returns `(out, mask)`.
  - `x`: `float64` array of any shape. `p`: drop probability, $0 \le p < 1$. `rng`: a `np.random.Generator`.
  - In training, draw the random keep/drop pattern from `rng` (for example `rng.random(x.shape) >= p`), and return the **scaled** mask as a `float64` array with the shape of `x`, so its entries are `0` or `1 / (1 - p)`. `out = x * mask`.
  - With `train=False`, return `(x, None)` unchanged (a copy of `x` is fine too). Do not draw from `rng`.
  - `p = 0` keeps everything: `out` equals `x` and the mask is all ones.
  - Raise `ValueError` if `p < 0` or `p >= 1` (with `p = 1` every unit is dropped and the scale would be infinite).
- `dropout_backward(dout, mask)` returns `dx`. Dropout is elementwise multiplication by `mask`, so `dx = dout * mask`. If `mask` is `None` (eval mode), return `dout`.

Do not modify the inputs.

## Example

```python
>>> x = np.ones((2, 4))
>>> out, mask = dropout_forward(x, 0.5, np.random.default_rng(0))
>>> mask               # each entry is 0 or 1 / (1 - 0.5) = 2
array([[2., 0., 0., 0.],
       [2., 2., 2., 2.]])
>>> out, mask = dropout_forward(x, 0.5, np.random.default_rng(0), train=False)
>>> out, mask
(array([[1., 1., 1., 1.],
       [1., 1., 1., 1.]]), None)
```

(Your exact 0/2 pattern depends on how you draw from `rng`; the checks only test the statistics and the 0 or `1/(1-p)` values.)

## Constraints

- NumPy only. Draw all randomness from `rng`.
- `p` may be very close to 1 (like 0.95); the output must still average to `x`.
