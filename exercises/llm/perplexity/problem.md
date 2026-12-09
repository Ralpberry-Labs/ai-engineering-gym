# Perplexity with padding

**Perplexity** is the standard intrinsic metric for a language model. It is the exponential of the average negative log-likelihood (NLL) per token:

$$\text{PPL} = \exp\Big(\frac{1}{N} \sum_{\text{counted } t} -\log p(y_t \mid y_{<t})\Big)$$

A perplexity of 10 means the model is, on average, as unsure as if it picked uniformly among 10 tokens. Lower is better; 1 is perfect.

Three details make or break the number:

- **Shift by one.** A causal LM's output at position $t$ predicts the token at $t + 1$.
- **Padding.** Batches pad short sequences. Pad targets are marked with `ignore_index` (PyTorch's default is `-100`) and must not count.
- **Token weighting.** The mean is over all counted tokens in the batch, not a mean of per-sequence means.

## Task

Write in `solution.py`:

- `token_nll(logits, targets, ignore_index=-100)`: `logits` is `(B, T, V)`, `targets` is `(B, T)` ints. Return `(B, T)` floats: $-\log \text{softmax}(\text{logits})[\text{target}]$, and `0.0` wherever `targets == ignore_index`. Use a stable log-softmax.
- `perplexity(logits, input_ids, ignore_index=-100)`: `logits` is the model output for `input_ids`, both with length `T`. Score `logits[:, :-1]` against `input_ids[:, 1:]`, skip ignored targets, return `exp(total NLL / number of counted tokens)` as a Python float. Raise `ValueError` if nothing is counted.

## Example

```python
>>> perplexity(np.zeros((1, 8, 10)), np.array([[3, 1, 4, 1, 5, 9, 2, 6]]))
10.000000000000007                     # a uniform model over 10 tokens: 10
>>> token_nll(np.array([[[1000.0, 0.0, -1000.0]]]), np.array([[2]]))
array([[2000.]])                       # finite, even though p underflows to 0
```

## Constraints

- NumPy only. No Python loops over tokens.
- Never use `ignore_index` itself as an array index.
