For a stable sigmoid, compute `e = np.exp(-np.abs(z))`. It never overflows. Then use `1/(1+e)` where `z >= 0` and `e/(1+e)` where `z < 0`.
---
Compute the loss from the logits `z`, not from `p`: `np.mean(np.logaddexp(0, z) - y * z)`. Add `0.5 * l2 * np.sum(w**2)` and nothing for `b`.
---
The gradient is the famous `p - y`: `dw = X.T @ (p - y) / n + l2 * w` and `db = mean(p - y)`. `predict` compares `predict_proba(...)` with the threshold and casts to `int`.
