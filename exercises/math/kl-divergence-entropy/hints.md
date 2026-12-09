Everything is one pattern: an elementwise `p * log(something)`, then `np.sum(..., axis=axis)`. Write a helper for the elementwise part.
---
`np.where(p > 0, p * np.log(p), 0)` still evaluates `log(0)` and warns, and `0 * -inf` is `nan` inside the unused branch. Replace the argument of the log first: `safe = np.where(p > 0, p, 1.0)`, so `log(1) = 0` where `p` is zero.
---
Floor `q` with `np.maximum(q, eps)` before the log. Then `kl = cross_entropy(p, q) - entropy(p)`, which handles every zero case for free.
