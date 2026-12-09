For RMSNorm, `np.mean(x * x, axis=-1, keepdims=True)` gives one mean square per vector with a shape that broadcasts back over `x`.
---
`@` works on any leading dimensions: `(2, 5, 8) @ (8, 16)` is `(2, 5, 16)`. You do not need to reshape.
---
`np.exp(-z)` overflows for `z = -1000`. Write the sigmoid as `0.5 * (1 + np.tanh(z / 2))`, which is the same function and never overflows.
