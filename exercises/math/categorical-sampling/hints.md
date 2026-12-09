`cdf = np.cumsum(probs, axis=-1)`. The last column, `cdf[..., -1:]`, is each row's total. Multiply `u[..., None]` by it to get a target with a trailing axis that broadcasts against `cdf`.
---
The index you want equals the number of cdf entries that are `<= target`: `np.sum(cdf <= target, axis=-1)`. Using `<` instead would let a zero-weight category win when the target sits exactly on its (empty) interval.
---
Gumbel-max is one line: `np.argmax(logits + g, axis=-1)`. `-inf + g` is still `-inf`, so masked entries lose automatically. Cast results with `.astype(np.int64)`.
