`rng.uniform(low, high, size=(fan_in, fan_out))` and `rng.normal(mean, std, size=...)` both use the generator you were given. `np.random.uniform(...)` does not.
---
`rng.normal` takes the **standard deviation**, not the variance: pass `np.sqrt(2 / fan_in)`.
---
The uniform bound is not the standard deviation. $U(-a, a)$ has variance $a^2/3$, which is why the 6 appears: $a^2/3 = 2/(\text{fan\_in} + \text{fan\_out})$.
