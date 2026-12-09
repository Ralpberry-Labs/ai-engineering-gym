A plain `reshape(B, H, T, dh)` is wrong: it cuts the flat memory in the wrong place. Reshape to `(B, T, H, dh)` first, which splits only the feature axis, then `transpose(0, 2, 1, 3)`.
---
`merge_heads` is the same two steps backwards: `transpose(0, 2, 1, 3)` to get `(B, T, H, dh)`, then `reshape(B, T, H * dh)`.
---
Your attention function from the previous exercise already works on `(..., T, dh)`, so it handles all heads in one call. Its `sqrt(d)` uses `q.shape[-1]`, which is the head size after the split.
