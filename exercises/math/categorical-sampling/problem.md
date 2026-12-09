# Sampling from categorical distributions

Every token an LLM generates is a draw from a categorical distribution over the
vocabulary. Sampling code takes the randomness as an input (uniform draws or
noise), so it is deterministic and testable. You will write the two standard methods.

**Inverse CDF.** Lay the probabilities end to end on $[0, 1)$ and see where a uniform
draw $u$ lands. Category $k$ owns the interval $[\,\text{cdf}_{k-1}, \text{cdf}_k)$, so
pick the smallest $k$ with $\text{cdf}_k > u$.

**Gumbel-max.** Add independent Gumbel noise $g_k = -\log(-\log u_k)$ to the logits
and take the argmax. The result is distributed exactly as $\text{softmax}(\text{logits})$,
with no softmax and no normalization.

## Task

Write three functions:

- `sample_inverse_cdf(probs, u)`: `probs` has shape `(..., K)` with nonnegative weights that **may not sum to 1**; scale `u` by each row's total. `u` has shape `(...)` with values in `[0, 1)`. Return an `int64` array of shape `(...)`: the smallest `k` with `cdf[k] > u * total`. A category with weight 0 must never be returned.
- `gumbel_from_uniform(u)`: turn uniforms in `(0, 1)` into standard Gumbel noise, $-\log(-\log u)$. Same shape as `u`.
- `sample_gumbel_max(logits, g)`: `logits` and `g` have shape `(..., K)`. Return the `int64` argmax of `logits + g` over the last axis, shape `(...)`. Logits of `-inf` (masked tokens) must never be chosen.

## Example

```python
>>> p = np.array([[0.2, 0.5, 0.3]] * 4)
>>> sample_inverse_cdf(p, np.array([0.1, 0.25, 0.65, 0.75]))
array([0, 1, 1, 2])
>>> sample_inverse_cdf(np.array([0.0, 1.0, 0.0]), 0.0)   # weight-0 category 0 is skipped
np.int64(1)
>>> sample_gumbel_max(np.array([0.0, 2.0, -np.inf]), np.array([1.5, 0.0, 9.0]))
np.int64(1)
```

## Constraints

- NumPy only. Do not call `np.random` inside your functions; all randomness comes from the arguments.
- No loops over the batch. `np.cumsum` and a comparison are enough for the inverse CDF.
