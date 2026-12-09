Normalize instead of dividing per pair: compute the row norms once with `np.linalg.norm(X, axis=1)`, then `scores = (X @ q) / (row_norms * query_norm)`.
---
Zero vectors give 0/0. Use `np.divide(dots, denom, out=np.zeros(N), where=denom > 0)` so those entries stay 0 instead of becoming `nan`.
---
`np.argsort(-scores, kind="stable")` sorts highest first and keeps equal scores in their original row order. Slicing `[:k]` handles `k > N` for free. Reversing an ascending argsort (`[::-1]`) puts ties in the wrong order.
