`np.abs(w).max(axis=0)` gives one absmax per column. `np.where(amax > 0, amax / 127, 1.0)` handles all-zero columns.
---
`.astype(np.int8)` truncates toward zero and wraps out-of-range values. Always `np.round` and `np.clip` first, then cast.
---
NumPy keeps the dtype in `int8 @ int8`, so the sums wrap around. Cast both sides with `.astype(np.int32)` before the `@`, then multiply the int32 result by the row scales `(..., 1)` and column scales `(d_out,)`.
