Shift each row by its max first: `z = logits - logits.max(axis=1, keepdims=True)`. Then `log_probs = z - log(sum(exp(z)))` never overflows.
---
Pick the correct-class log-probability of every row with `log_probs[np.arange(N), y]`. The loss is minus their **mean**.
---
For the gradient, start from the probabilities `np.exp(log_probs)` (a new array), subtract 1 at `[np.arange(N), y]`, then divide by `N` because the loss is a mean.
