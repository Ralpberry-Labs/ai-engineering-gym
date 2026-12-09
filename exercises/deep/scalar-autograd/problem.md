# Scalar autograd engine

Every deep learning framework has an autograd engine. You write the forward pass; it records each operation in a graph and then walks that graph backwards to compute every gradient with the chain rule. PyTorch's `loss.backward()` is exactly this, on tensors instead of scalars.

You will build the scalar version. It is small, but it has every idea that matters: a graph of nodes, a local derivative per operation, gradient accumulation, and a topological order for the backward pass.

## Task

Write a class `Value` in `solution.py`. A `Value` wraps one Python float.

- `Value(data)` stores `self.data = float(data)` and `self.grad = 0.0`. The constructor is given to you; it also keeps the parent nodes (`_prev`) and a `_backward` closure that does nothing by default.
- Operators, each returning a **new** `Value` that remembers its inputs:
  - `a + b`, `a - b`, `a * b`, `a / b`, `-a`, where either side may be a `Value` or a plain number (`2 * a`, `1 - a`, `3 / a` must work too, so add `__radd__`, `__rsub__`, `__rmul__`, `__rtruediv__`).
  - `a ** n` where `n` is a plain `int` or `float` (not a `Value`).
  - `a.tanh()`, `a.relu()`, `a.exp()`.
- `out.backward()` sets `out.grad = 1.0` and fills in `.grad` on every `Value` that `out` depends on, so that `v.grad` is $\partial\,\text{out} / \partial v$.

Two rules make this correct on real graphs:

1. **Accumulate.** If a value is used more than once (`x * x`, or `h` feeding two branches), its gradient is the **sum** over all uses. Always `+=`, never `=`.
2. **Topological order.** A node may only push its gradient to its inputs after it has received gradient from *every* node that uses it. Sort the graph topologically (children after parents in the forward pass), then call each node's `_backward` in reverse order.

Local derivatives you need: for $t = \tanh(x)$, $dt/dx = 1 - t^2$. For $\text{relu}(x)$ the derivative is 1 when $x > 0$, else 0. For $x^n$ it is $n x^{n-1}$. Division `a / b` can be written as `a * b**-1`.

## Example

```python
>>> a, b = Value(2.0), Value(-3.0)
>>> c = a * b + a          # c = -4
>>> c.backward()
>>> a.grad, b.grad         # dc/da = b + 1, dc/db = a
(-2.0, 2.0)
>>> x = Value(0.5)
>>> y = (2 * x).tanh()
>>> y.backward(); round(x.grad, 6)
0.839949
```

## Constraints

- Pure Python (NumPy is allowed but not needed). No recursion limit tricks: graphs in the checks have at most a few hundred nodes, so a recursive DFS is fine.
- `backward()` is called once per graph, on a fresh graph. Gradients start at `0.0`.
- `relu` gradient at exactly 0 is 0.
