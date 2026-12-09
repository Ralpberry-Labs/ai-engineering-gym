Get the visiting order with `np.argsort(-scores, kind="stable")`: highest score first, and the stable sort keeps equal scores in document order.
---
Keep a running `left = budget`. For each chunk in that order, compute its token count once; if `cost <= left`, take it and subtract. If not, `continue` rather than `break`: a later, smaller chunk may still fit.
---
You visited chunks in score order, so the list you built is in score order too. `sorted(chosen)` puts it back in document order.
