Start with your own float copy, `x = np.array(x0, dtype=float)`, and `v = np.zeros_like(x)`. Store copies of `x` in a list, starting with `x0`, and `np.stack` them at the end.
---
Momentum adds the raw gradient to `beta * v`. It is not the average `beta * v + (1 - beta) * g`; that version (used by Adam) moves 10x slower at the same learning rate.
---
For Nesterov, evaluate the gradient at the look-ahead point `x - lr * beta * v` using the *old* `v`, then update `v`, then `x`. Avoid `x -= ...` if `x` could still be the caller's array.
