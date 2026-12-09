Pad once with `np.pad(x, ((0, 0), (0, 0), (P, P), (P, P)))`, and compute `Ho`, `Wo` from the formula with `+ 2 * P`.
---
Loop over the kernel offsets `(u, v)` only. For a fixed offset, the pixel each patch sees is a strided slice: `xp[:, :, u : u + S*Ho : S, v : v + S*Wo : S]`, shape `(N, C, Ho, Wo)`. Store it in an array of shape `(N, C, KH, KW, Ho, Wo)`.
---
To get rows in `(i, j)` order and columns in `(c, kh, kw)` order, transpose to `(N, Ho, Wo, C, KH, KW)` and reshape to `(N, Ho*Wo, C*KH*KW)`. Then `cols @ w.reshape(F, -1).T + b` is `(N, Ho*Wo, F)`; transpose to `(N, F, Ho*Wo)` and reshape.
