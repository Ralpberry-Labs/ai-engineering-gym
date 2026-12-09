# Numerical gradients and gradient checking

When you write a backward pass by hand, you need proof it is right. The standard
proof is to compare it with a gradient computed from the definition of a
derivative. The **central difference** is accurate to $O(\epsilon^2)$:

$$\frac{\partial f}{\partial x_i} \approx \frac{f(x + \epsilon e_i) - f(x - \epsilon e_i)}{2\epsilon}$$

where $e_i$ nudges only entry $i$. The one-sided version $\frac{f(x+\epsilon e_i) - f(x)}{\epsilon}$ is only $O(\epsilon)$ accurate, which is not enough to catch subtle bugs.

## Task

Write three functions:

- `numerical_gradient(f, x, eps=1e-5)`: `f` takes an array shaped like `x` and returns a scalar. Return the central-difference gradient as a float array of the same shape as `x`. `x` can have any shape and may be an integer array. Each call to `f` must see `x` with **exactly one** entry nudged. Do not modify the caller's `x`.
- `rel_error(a, b, eps=1e-12)`: relative error between two arrays,
  $$\frac{\|a - b\|_2}{\max(\|a\|_2 + \|b\|_2,\ \epsilon)}$$
  with norms over all entries. Return a Python float. Two all-zero arrays give `0.0`, not `nan`.
- `gradcheck(f, x, analytic, eps=1e-5, tol=1e-6)`: return a tuple `(ok, err)` where `err = rel_error(analytic, numerical_gradient(f, x, eps))` and `ok` is `err < tol`.

## Example

```python
>>> f = lambda x: np.sum(x ** 2)
>>> numerical_gradient(f, np.array([1.0, -2.0, 3.0]))
array([ 2., -4.,  6.])
>>> rel_error(np.zeros(3), np.zeros(3))
0.0
>>> ok, err = gradcheck(f, np.array([1.0, 2.0]), np.array([2.0, 4.0]))
>>> ok
True
```

## Constraints

- NumPy only. A Python loop over the entries of `x` is expected here.
- Use the central difference, not the one-sided one.
