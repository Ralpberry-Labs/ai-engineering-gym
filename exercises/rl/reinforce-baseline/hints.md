Build the advantages first and treat them as fixed numbers: `A = G - G.mean()`, then divide by `A.std() + eps` when normalizing.
---
Get log-probabilities with the stable log-softmax (`z - max`, then subtract the log-sum-exp), and pick each row's taken action with `logp[np.arange(B), actions]`. The loss is the negative mean of `A * logp_taken`.
---
The gradient of `log softmax(z)[a]` with respect to `z` is `onehot(a) - softmax(z)`. Multiply each row by `-A_i / B` (the minus from the loss, the `1/B` from the mean).
