Log-softmax first: `z = logits - max`, then `log_probs = z - log(sum(exp(z)))`. Then pick each target's entry with `np.take_along_axis(log_probs, targets[..., None], axis=-1)`.
---
Before indexing, replace ignored targets with any valid id (e.g. `np.where(valid, targets, 0)`), then zero those positions in the result with the same `valid` mask.
---
In `perplexity`, the counted tokens are `input_ids[:, 1:] != ignore_index`. Sum all NLL values in the batch and divide by that count, once.
