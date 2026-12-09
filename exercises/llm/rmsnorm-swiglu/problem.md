# RMSNorm and SwiGLU feed-forward

Every Llama-style transformer layer has two halves: attention and a feed-forward network (FFN).
Each half is wrapped the same way: normalize, transform, add back to the input (a *pre-norm residual*).
This exercise builds the FFN half.

**RMSNorm** rescales each vector to unit root-mean-square, then multiplies by a learned weight. Unlike LayerNorm it does not subtract the mean and has no bias:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\tfrac{1}{D}\sum_j x_j^2 + \varepsilon}} \odot w$$

**SwiGLU** is a gated FFN. One projection (the gate) goes through SiLU and multiplies a second projection (up), then a third projection brings it back to width $D$:

$$\text{FFN}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot x W_{\text{up}}\big) W_{\text{down}}, \qquad \text{SiLU}(z) = z \cdot \sigma(z)$$

## Task

Write three functions in `solution.py`:

- `rms_norm(x, weight, eps=1e-6)`: `x` is `(..., D)`, `weight` is `(D,)`. Normalize over the last axis. Return the same shape.
- `swiglu_ffn(x, w_gate, w_up, w_down)`: `x` is `(..., D)`, `w_gate` and `w_up` are `(D, H)`, `w_down` is `(H, D)`. Return `(..., D)`.
- `mlp_block(x, norm_weight, w_gate, w_up, w_down, eps=1e-6)`: return `x + swiglu_ffn(rms_norm(x, norm_weight, eps), ...)`.

SiLU must stay finite for pre-activations like $\pm 1000$.

## Example

```python
>>> rms_norm(np.array([3.0, 4.0]), np.ones(2), eps=0.0)
array([0.84852814, 1.13137085])
>>> rms_norm(np.full(4, 5.0), np.array([1.0, 2.0, 3.0, 4.0]), eps=0.0)
array([1., 2., 3., 4.])
```

## Constraints

- NumPy only. Work for any number of leading batch dimensions.
- Put `eps` inside the square root, as Llama does.
