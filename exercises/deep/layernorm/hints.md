Compute the stats with `x.mean(axis=-1, keepdims=True)` and `x.var(axis=-1, keepdims=True)`. `keepdims` keeps a size-1 last axis so the subtraction broadcasts for any number of leading dims.
---
`(x - mu) / np.sqrt(var + eps)`: eps inside the root. With `np.sqrt(var) + eps`, inputs with a variance near or below eps come out very different.
---
`dgamma` sums over every axis except the last: `axis=tuple(range(dout.ndim - 1))`. Using `axis=0` only works for 2-D input.
---
Cache `x_hat`, `1/sqrt(var + eps)` and `gamma`. Then `g = dout * gamma` and `dx = rstd * (g - g.mean(-1, keepdims=True) - x_hat * (g * x_hat).mean(-1, keepdims=True))`.
