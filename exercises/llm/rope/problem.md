# Rotary position embeddings (RoPE)

Llama, Mistral, Qwen and most modern LLMs do not add a position vector to the embeddings.
Instead they **rotate** each query and key by an angle that grows with the token's position.
Because rotations compose, the dot product of a query at position $m$ and a key at position $n$ depends only on $m - n$.

Split a head vector of size $d$ into two halves. Dimension $i$ (for $i < d/2$) is paired with dimension $i + d/2$, and the pair is rotated by the angle

$$\theta_i(p) = p \cdot \text{base}^{-2i/d}$$

$$\begin{aligned} y_i &= x_i \cos\theta_i - x_{i+d/2} \sin\theta_i \\ y_{i+d/2} &= x_{i+d/2} \cos\theta_i + x_i \sin\theta_i \end{aligned}$$

This is the "rotate half" layout used by Hugging Face Llama checkpoints.

## Task

Write `apply_rope(x, positions, base=10000.0)` in `solution.py`.

- `x` has shape `(batch, heads, seq, head_dim)`. It holds queries or keys.
- `positions` is an int array of shape `(seq,)` (same for every sequence in the batch) or `(batch, seq)` (one row per sequence). Use these values, not `0..seq-1`: during decoding with a KV cache, the one new token sits at position 512, not 0.
- Return a new float array of the same shape as `x`. Do not modify `x`.
- If `head_dim` is odd, raise `ValueError`.

## Example

```python
>>> x = np.array([1.0, 0.0, 0.0, 1.0]).reshape(1, 1, 1, 4)
>>> apply_rope(x, np.array([3])).ravel()
array([-0.9899925 , -0.0299955 ,  0.14112001,  0.99955003])
```

Pair (0, 2) turns by 3 radians; pair (1, 3) turns by $3 \cdot 10000^{-1/2} = 0.03$.

## Constraints

- NumPy only. No loops over batch, heads or sequence.
