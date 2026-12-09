# Scaled dot-product attention with masks

Attention is how each token gathers information from other tokens. Every query scores every key, the scores become weights with a softmax, and the output is the weighted average of the values:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V$$

Real models always run it with **masks**:

- A **padding mask** stops queries from reading pad tokens in a batch of different-length sequences.
- A **causal mask** stops a token from reading tokens after it, so a language model cannot peek at the answer.

## Task

Write `attention(q, k, v, mask=None, causal=False)` in `solution.py`. Return a tuple `(out, weights)`.

- `q` is `(..., Tq, d)`, `k` is `(..., Tk, d)`, `v` is `(..., Tk, dv)`. The leading `...` dims (batch, heads) can be anything and match across inputs.
- `weights` is `(..., Tq, Tk)` and `out` is `(..., Tq, dv)`.
- `mask` is a boolean array that broadcasts to `(..., Tq, Tk)`. `True` means "may attend". Blocked weights must be exactly 0, and each row still sums to 1. Apply it **before** the softmax.
- `causal=True` lets query `i` see key `j` only if `j <= i + (Tk - Tq)`. When `Tq == Tk` that is the usual lower triangle. When `Tq < Tk` (new tokens on top of cached keys) the queries are the *last* `Tq` positions.
- If both are given, a key must pass both.
- A query that may attend no key at all gets an all-zero weight row and an all-zero output. No `nan`.

## Example

```python
>>> q = np.array([[2.0, 0.0]])
>>> k = np.array([[1.0, 0.0], [0.0, 1.0]])
>>> v = np.array([[10.0], [20.0]])
>>> out, w = attention(q, k, v)
>>> w
array([[0.80437...,  0.19562...]])
>>> out
array([[11.9562...]])
```

## Constraints

- NumPy only. No loops over batch, heads or queries.
- Do not modify the inputs. Stay finite when scores are in the thousands.
