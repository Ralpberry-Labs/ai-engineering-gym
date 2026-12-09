# Gradient descent, momentum and Nesterov

Every optimizer used to train neural networks is a refinement of gradient descent.
Momentum and Nesterov momentum are the two refinements inside SGD in PyTorch, and
the idea behind Adam's first moment.

With gradient $g(x)$, learning rate $\eta$ and momentum $\beta$, starting from $v_0 = 0$:

| method | update |
|---|---|
| `"gd"` | $x_{t+1} = x_t - \eta\, g(x_t)$ |
| `"momentum"` | $v_{t+1} = \beta v_t + g(x_t)$, then $x_{t+1} = x_t - \eta\, v_{t+1}$ |
| `"nesterov"` | $v_{t+1} = \beta v_t + g(x_t - \eta \beta v_t)$, then $x_{t+1} = x_t - \eta\, v_{t+1}$ |

Momentum keeps a running sum of past gradients, so it speeds up along consistent
directions and damps zig-zags across a narrow valley. Nesterov evaluates the
gradient at the point momentum is about to carry you to, which corrects overshoot earlier.

## Task

Write `minimize(grad, x0, lr, steps, method="gd", beta=0.9)`:

- `grad` takes a 1-D float array of shape `(d,)` and returns its gradient, shape `(d,)`.
- `x0` is the start point, shape `(d,)`. It may be an integer array.
- Run exactly `steps` updates and return the trajectory as a float array of shape `(steps + 1, d)`. Row 0 is `x0`; row `t` is $x_t$.
- Raise `ValueError` for any other `method`.
- Do not modify `x0`.

## Example

```python
>>> grad = lambda x: x                      # f(x) = x^2 / 2
>>> minimize(grad, np.array([1.0]), lr=0.1, steps=2, method="gd").ravel()
array([1.  , 0.9 , 0.81])
>>> minimize(grad, np.array([1.0]), lr=0.1, steps=2, method="momentum").ravel()
array([1.  , 0.9 , 0.72])
>>> minimize(grad, np.array([1.0]), lr=0.1, steps=2, method="nesterov").ravel()
array([1.   , 0.9  , 0.729])
```

## Constraints

- NumPy only. A Python loop over steps is expected.
- Use exactly the update rules above (this momentum form is the one PyTorch's SGD uses, with no dampening).
