For top-k, the k-th largest value in each row is `np.sort(logits, axis=-1)[:, V - k]`. Compare against it with `>=` and use `np.where(..., logits, -np.inf)`.
---
For top-p, sort probabilities with `order = np.argsort(-probs, kind="stable")` and `np.take_along_axis`. `np.cumsum(sorted_p) - sorted_p` is the mass strictly above each token. Map the keep flags back to vocabulary order with `np.put_along_axis`.
---
For sampling, `np.exp(x - max)` of the filtered logits gives unnormalized weights with zeros where `-inf` was. Take the cumulative sum and count how many entries are `<= u * total`. That count is the index, and it never runs past the last kept token.
