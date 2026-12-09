`np.maximum(x, 0.0)` returns a new array. Writing `x[x < 0] = 0` changes the caller's array, which in a real network is the stored activation the backward pass needs.
---
The ReLU gradient mask depends on the forward **input**, not on `dout`: `dout * (x > 0)`.
---
For GELU, let $t = \tanh u$. The product rule gives $\tfrac12(1+t) + \tfrac12 x (1 - t^2)\, u'(x)$ with $u'(x) = \sqrt{2/\pi}\,(1 + 3 \cdot 0.044715\, x^2)$.
---
For the sigmoid, compute `e = np.exp(-np.abs(x))`, which is never larger than 1. Then use `np.where(x >= 0, 1/(1+e), e/(1+e))`.
