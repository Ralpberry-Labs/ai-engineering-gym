Start with `m = -inf`, `l = 0` and `acc = 0`, shaped `(..., T, 1)`, `(..., T, 1)` and `(..., T, dv)`. Keeping a trailing axis of size 1 makes every update broadcast cleanly.
---
Per block: `m_new = max(m, s.max(-1))`, `p = exp(s - m_new)`, `alpha = exp(m - m_new)`. Then `l = alpha * l + p.sum(-1)` and `acc = alpha * acc + p @ v_block`. Both totals need `alpha`.
---
If a query has seen only masked keys, `m_new` is `-inf` and `s - m_new` is `-inf - (-inf) = nan`. Subtract `where(isfinite(m_new), m_new, 0)` instead: then `p` is 0 and `alpha = exp(-inf) = 0`, both exactly right.
---
For the causal mask in block `[start, stop)`, compare key positions `np.arange(start, stop)` against query positions `np.arange(T)[:, None] + S - T`.
