Keep what the backward pass needs in the cache: `x`, `W` and the activation `a = tanh(z)`. You don't need `z` itself, because `tanh'(z) = 1 - a**2`.
---
Walk backwards: `da = 2 * a / (N * H)`, then `dz = da * (1 - a**2)`. The mean is over *all* `N * H` entries, not just the batch.
---
For `z = x @ W + b`: `dW = x.T @ dz`, `dx = dz @ W.T`, and `db = dz.sum(axis=0)`. Check each result's shape against the parameter it belongs to.
