`np.repeat(x, n_rep, axis=1)` repeats each element in place (`a a b b`). `np.tile` repeats the whole block (`a b a b`), which pairs query heads with the wrong kv heads.
---
Once `k` and `v` have `H_q` heads, the rest is ordinary batched attention.
---
Production kernels avoid the copy: reshape `q` to `(B, H_kv, g, T, d)` and let `k[:, :, None]` broadcast over the group axis. You can try that once the simple version passes.
