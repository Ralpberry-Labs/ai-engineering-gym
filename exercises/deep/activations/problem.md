# ReLU, GELU and a stable sigmoid

Without a nonlinearity between them, a stack of linear layers collapses into one linear layer. Activations are what make deep networks deep.

- **ReLU**, $\max(0, x)$, is the classic choice for CNNs and MLPs.
- **GELU** is the smooth activation used in BERT, GPT-2 and most transformer MLPs. Frameworks often use its tanh approximation:
$$\text{gelu}(x) = \tfrac12\, x \left(1 + \tanh u\right), \qquad u = \sqrt{2/\pi}\,\left(x + 0.044715\, x^3\right)$$
- **Sigmoid**, $\sigma(x) = 1 / (1 + e^{-x})$, is used for gates (LSTMs, SwiGLU's cousin SiLU $= x\,\sigma(x)$) and binary probabilities.

## Task

Write five functions in `solution.py`. Every input is a `float64` array of any shape, and every output has the same shape. Do not modify the inputs.

- `relu_forward(x)` returns $\max(0, x)$ elementwise.
- `relu_backward(dout, x)` returns `dx`: `dout` where `x > 0`, and `0` where `x <= 0` (use 0 as the gradient at exactly 0).
- `gelu(x)` returns the tanh approximation above.
- `gelu_backward(dout, x)` returns `dout * d gelu / dx`. Differentiate the formula: it is a product of $\tfrac12 x$ and $(1 + \tanh u)$, and $u$ depends on $x$ too.
- `sigmoid(x)` returns $\sigma(x)$, finite and accurate for any input, including $\pm 1000$.

For the sigmoid, $e^{-x}$ overflows for very negative $x$. Use $\sigma(x) = 1/(1+e^{-x})$ where $x \ge 0$ and the equivalent $e^{x} / (1 + e^{x})$ where $x < 0$. Either way, the exponent you compute is never positive.

## Example

```python
>>> relu_forward(np.array([-1.0, 0.0, 2.0]))
array([0., 0., 2.])
>>> relu_backward(np.array([5.0, 5.0, 5.0]), np.array([-1.0, 0.0, 2.0]))
array([0., 0., 5.])
>>> gelu(np.array([-1.0, 0.0, 1.0]))
array([-0.15880801,  0.        ,  0.84119199])
>>> sigmoid(np.array([-1000.0, 0.0, 1000.0]))
array([0. , 0.5, 1. ])
```

## Constraints

- NumPy only, fully vectorized (no Python loops over elements).
- No warnings-as-errors tricks: the stable sigmoid must not produce `inf` or `nan` anywhere.
