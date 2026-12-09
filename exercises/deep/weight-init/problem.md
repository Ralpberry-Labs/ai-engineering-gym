# Xavier and He weight initialization

If weights start too large, activations and gradients explode as they pass through layers. Too small, and they vanish. Good initializers pick the weight variance so that the scale of the signal stays about the same from layer to layer.

For a weight matrix `W` of shape `(fan_in, fan_out)` (the layout used by `linear_forward`, `y = x @ W`):

- **Xavier / Glorot uniform** (for tanh or linear layers) keeps both forward and backward variance balanced:
$$W \sim U(-a, a), \qquad a = \text{gain} \cdot \sqrt{\frac{6}{\text{fan\_in} + \text{fan\_out}}}$$
This gives $\text{Var}(W) = \text{gain}^2 \cdot \frac{2}{\text{fan\_in} + \text{fan\_out}}$, because $U(-a, a)$ has variance $a^2/3$.
- **He / Kaiming normal** (for ReLU layers, fan-in mode). ReLU zeroes half the signal, so the variance is doubled:
$$W \sim \mathcal{N}\!\left(0,\; \frac{2}{\text{fan\_in}}\right)$$

## Task

Write two functions in `solution.py`. Both return a `float64` array of shape `(fan_in, fan_out)`.

- `xavier_uniform(fan_in, fan_out, rng, gain=1.0)`
- `he_normal(fan_in, fan_out, rng)`

`rng` is a `np.random.Generator` (from `np.random.default_rng(seed)`). Draw **only** from it (`rng.uniform`, `rng.normal`), never from the global `np.random` functions, so that a seed reproduces the same weights.

## Example

```python
>>> W = xavier_uniform(256, 512, np.random.default_rng(0))
>>> W.shape, float(np.abs(W).max()) <= np.sqrt(6 / 768)
((256, 512), True)
>>> round(float(W.var()), 5)      # close to 2 / 768 = 0.0026
0.0026
>>> round(float(he_normal(1000, 10, np.random.default_rng(0)).std()), 3)   # close to sqrt(2/1000) = 0.0447
0.045
```

## Constraints

- NumPy only. Draw everything from `rng`.
- `fan_in`, `fan_out` are positive ints.
