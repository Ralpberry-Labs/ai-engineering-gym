Compute the angles once: `inv_freq = base ** (-2 * np.arange(d // 2) / d)` and `angles = positions[..., None] * inv_freq`. That gives `(seq, d/2)` or `(batch, seq, d/2)`.
---
To broadcast against `(batch, heads, seq, d/2)`, a `(seq, d/2)` table already works. A `(batch, seq, d/2)` table needs a heads axis: `angles[:, None]`.
---
Take `x1 = x[..., :half]` and `x2 = x[..., half:]`, compute the two rotated halves, and `np.concatenate` them. Building a new array keeps the caller's `x` untouched.
