# Fused softmax cross-entropy loss

Classifiers and language models are trained with cross-entropy: the negative log-probability that the model gives the correct class. An LLM's pretraining loss is this function applied to every token position, with the vocabulary as the classes.

For one example with logits $z \in \mathbb{R}^C$ and correct class $y$:

$$\ell = -\log \text{softmax}(z)_y = -z_y + \log \sum_j e^{z_j}$$

Frameworks fuse softmax and cross-entropy into one op because the combined gradient is very simple:

$$\frac{\partial \ell}{\partial z} = \text{softmax}(z) - \text{onehot}(y)$$

## Task

Write `softmax_cross_entropy(logits, y)` in `solution.py`.

- `logits`: `float64` array of shape `(N, C)`.
- `y`: integer array of shape `(N,)` with values in `0 .. C-1`.
- Return a tuple `(loss, dlogits)`:
  - `loss` is a Python `float` (or 0-d value): the **mean** of $\ell$ over the `N` examples.
  - `dlogits` has shape `(N, C)` and is the gradient of that mean loss, so each row is $(\text{softmax}(z_n) - \text{onehot}(y_n)) / N$.

It must stay finite for logits around $\pm 1000$ (shift by the row max). Do not modify the inputs.

## Example

```python
>>> logits = np.array([[2.0, 1.0, 0.1],
...                    [0.5, 2.5, 0.0]])
>>> y = np.array([0, 1])
>>> loss, dlogits = softmax_cross_entropy(logits, y)
>>> round(float(loss), 6)
0.306882
>>> dlogits.round(4)
array([[-0.1705,  0.1212,  0.0493],
       [ 0.0556, -0.0893,  0.0337]])
```

## Constraints

- NumPy only, no loops over the batch. Pick each row's correct logit with integer indexing: `z[np.arange(N), y]`.
- Each row of `dlogits` sums to 0.
