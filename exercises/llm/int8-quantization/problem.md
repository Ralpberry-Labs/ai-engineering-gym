# Int8 per-channel quantization

A 70B model in float16 needs 140 GB. Stored as int8 it needs 70 GB, and int8 matmuls run faster on most hardware. **Symmetric quantization** maps floats to integers with one scale:

$$s = \frac{\max |w|}{127}, \qquad q = \text{clip}\big(\text{round}(w / s), -127, 127\big), \qquad \hat w = q \cdot s$$

Rounding keeps every error within half a step: $|w - \hat w| \le s/2$.

One scale for the whole matrix is a bad idea. LLM weights have **outlier channels** with values 50x bigger than the rest. A single scale sized for the outlier leaves the small channels with only a few integer levels. So production int8 uses one scale **per output channel** (per column of $W$ in `x @ W`).

For the matmul, activations are quantized too, one scale per row (per token). The int8 products are summed in **int32**, because a sum of 256 products of size up to $127^2$ is far beyond what int8 (or int16) can hold. Then the result is rescaled:

$$y_{ij} \approx s^x_i \, s^w_j \sum_k q^x_{ik} \, q^w_{kj}$$

## Task

Write in `solution.py`:

- `quantize_per_channel(w)`: `w` is `(d_in, d_out)` float. Return `(q, scale)`: `q` is `int8` of the same shape, `scale` is float `(d_out,)` with `scale[j] = max|w[:, j]| / 127`. Round to nearest (`np.round`) and clip to `[-127, 127]`. An all-zero column gets `scale = 1.0` and `q = 0`.
- `dequantize(q, scale)`: return the float64 array `q * scale`.
- `int8_matmul(x, q, scale)`: `x` is `(..., d_in)` float. Quantize `x` the same way with one scale per row (last axis); an all-zero row gets scale 1.0. Multiply the integer arrays with an int32 accumulator, then multiply by both scales. Return float64 `(..., d_out)`.

## Example

```python
>>> q, s = quantize_per_channel(np.array([[1.0], [-2.54], [0.254]]))
>>> s
array([0.02])
>>> q.ravel()
array([  50, -127,   13], dtype=int8)
>>> dequantize(q, s).ravel()
array([ 1.  , -2.54,  0.26])
```

## Constraints

- NumPy only. Do not modify the inputs.
- `int8_matmul` must match the float matmul `x @ w` to within about 2% relative error on normal data.
