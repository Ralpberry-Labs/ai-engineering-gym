Softmax does not change if you add the same constant to every logit: the constant cancels between numerator and denominator.
---
Subtract the maximum along the axis first: `z = x - x.max(axis=axis, keepdims=True)`. Now the largest exponent is `e^0 = 1`, so nothing overflows.
---
For log-softmax, don't take the log of the probabilities. Use `log(softmax(x)) = z - log(sum(exp(z)))`. That's the log-sum-exp trick, and `keepdims=True` keeps the shapes broadcastable.
