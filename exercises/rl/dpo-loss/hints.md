Compute the two policy-vs-reference log-ratios first. The implicit rewards are `beta * (policy - ref)` for each side, and `z` is their difference.
---
Per pair: `-(1 - eps) * log_sigmoid(z) - eps * log_sigmoid(-z)`, with `log_sigmoid(x) = -np.logaddexp(0, -x)` so nothing overflows.
---
Chain rule: `dloss/dz = (-(1 - eps) * sigmoid(-z) + eps * sigmoid(z)) / B`. Since `z = beta * (pc - pr - ...)`, the gradient for `policy_chosen` is `beta * dloss/dz` and for `policy_rejected` it is `-beta * dloss/dz`. Get sigmoid as `exp(log_sigmoid(x))` to keep it stable.
