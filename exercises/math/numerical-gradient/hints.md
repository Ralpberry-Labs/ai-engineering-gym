Make your own float copy first: `x = np.array(x, dtype=float)`. It protects the caller's array, and it stops an integer array from silently rounding `x[i] + 1e-5` back to `x[i]`.
---
`np.ndindex(x.shape)` walks every index of an array of any shape. For each index, save the old value, set `old + eps`, call `f`, set `old - eps`, call `f`, then put `old` back.
---
Forgetting to restore the entry means every later evaluation sees an earlier entry still shifted by `-eps`. For `rel_error`, divide by `max(den, eps)` so `0 / 0` never happens.
