# Sinusoidal position encoding

Attention by itself has no idea of order: shuffle the tokens and the outputs shuffle with them.
The original transformer ("Attention Is All You Need") fixes this by adding a fixed position vector to every token embedding.

For position $p$ and column $j$, with $i = \lfloor j / 2 \rfloor$:

$$\omega_i = \text{base}^{-2i/d_{\text{model}}}$$

$$PE[p, j] = \begin{cases} \sin(p\,\omega_i) & j \text{ even} \\ \cos(p\,\omega_i) & j \text{ odd} \end{cases}$$

So columns come in (sin, cos) pairs that share one frequency. Early pairs spin fast, late pairs spin slowly.

## Task

Write `sinusoidal_positions(seq_len, d_model, base=10000.0)` in `solution.py`.

- Return a float64 array of shape `(seq_len, d_model)`. Row `p` is the encoding of position `p` (starting at 0).
- Interleave the columns: sin, cos, sin, cos, ...
- If `d_model` is odd, the last column is a sin with frequency index $i = (d_{\text{model}} - 1)/2$.
- `seq_len = 0` returns an empty `(0, d_model)` array.

## Example

```python
>>> sinusoidal_positions(2, 4)
array([[0.        , 1.        , 0.        , 1.        ],
       [0.84147098, 0.54030231, 0.00999983, 0.99995   ]])
```

Row 0 is always `[0, 1, 0, 1, ...]` because $\sin 0 = 0$ and $\cos 0 = 1$.

## Constraints

- NumPy only. Vectorise it: no Python loop over positions.
