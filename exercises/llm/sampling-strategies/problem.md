# Sampling: temperature, top-k, top-p

A language model outputs one logit per vocabulary entry. Something still has to pick the next token. That step is the **sampler**, and its settings (`temperature`, `top_k`, `top_p`) are the knobs every LLM API exposes.

The standard pipeline, per row of a batch:

1. **Temperature**: divide logits by $T$. $T < 1$ sharpens, $T > 1$ flattens. $T = 0$ means greedy: take the argmax.
2. **Top-k**: keep only the $k$ highest logits.
3. **Top-p (nucleus)**: sort tokens by probability and keep the smallest prefix whose total probability reaches $p$.
4. **Sample** from the softmax of what is left.

Removed tokens get logit `-inf`, so their probability is exactly 0.

## Task

Write in `solution.py` (all `logits` are float arrays of shape `(B, V)`; return new arrays):

- `top_k_filter(logits, k)`: keep every logit `>=` the k-th largest in its row (so ties at the cut are kept). Others become `-inf`. If `k >= V`, keep all.
- `top_p_filter(logits, p)`: compute softmax probabilities, rank tokens from most to least likely (stable order on ties). Keep a token if the total probability of the tokens ranked **above** it is `< p`. The top token is always kept.
- `sample(logits, u, temperature=1.0, top_k=None, top_p=None)`: `u` is an array of `B` uniform draws in `[0, 1)`. Apply temperature, then top-k, then top-p (skip any that is `None`). Take the softmax of what is left and return the **first** index whose cumulative probability is greater than `u`. Return an int array of shape `(B,)`. If `temperature == 0`, return the argmax (lowest index on ties) and ignore `u`.

Passing `u` in, instead of calling a random generator inside, makes sampling reproducible and testable.

## Example

```python
>>> x = np.log(np.array([[0.05, 0.3, 0.5, 0.15]]))
>>> top_p_filter(x, 0.7)          # 0.5 alone is < 0.7, so 0.3 joins; then 0.8 >= 0.7
array([[-inf, -1.204, -0.693, -inf]])
>>> sample(np.log(np.array([[0.2, 0.5, 0.3]] * 3)), np.array([0.1, 0.25, 0.75]))
array([0, 1, 2])
```

## Constraints

- NumPy only. Vectorise over the batch.
- Never return an index outside `0..V-1`, even for `u` very close to 1.
- Do not modify the inputs.
