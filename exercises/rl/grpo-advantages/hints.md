Because groups are contiguous, `rewards.reshape(-1, group_size)` puts one prompt per row. Then every statistic is a `keepdims=True` reduction over `axis=1`, and `.reshape(-1)` gets you back to `(B,)`.
---
Use `std(axis=1, ddof=1)` and add `eps` before dividing. A group whose completions all got the same reward has std 0; the eps turns `0 / 0` into `0 / eps = 0`.
---
For k3, compute `r = ref_logp - logp`, then `np.expm1(r) - r` (same as `exp(r) - r - 1` but accurate for tiny `r`). Apply the mask with `np.where(mask > 0, kl, 0.0)`, not by multiplying: `inf * 0` is `nan`.
