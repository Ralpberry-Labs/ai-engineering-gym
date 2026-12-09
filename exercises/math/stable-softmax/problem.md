# Stable softmax and log-softmax

Softmax turns a vector of scores (logits) into probabilities:

$$\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

Written literally, it breaks: `np.exp(1000)` is `inf`, and `inf / inf` is `nan`.
Every real model hits logits that large, so production code never writes it that way.

## Task

Write two functions in `solution.py`:

- `softmax(x, axis=-1)` returns probabilities along `axis`: every value in `[0, 1]`, summing to 1 along `axis`.
- `log_softmax(x, axis=-1)` returns `log(softmax(x))`, computed so it stays finite even when a probability underflows to 0.

Both take a NumPy array of any shape and return an array of the same shape. Do not change the input array.

## Example

```python
>>> softmax(np.array([1.0, 2.0, 3.0]))
array([0.09003057, 0.24472847, 0.66524096])
>>> softmax(np.array([1000.0, 1001.0]))
array([0.26894142, 0.73105858])
>>> log_softmax(np.array([0.0, -1000.0]))
array([    0., -1000.])
```

## Constraints

- NumPy only. No `scipy.special`.
- Must work for any `axis`, including negative ones, on arrays with 1 to 4 dimensions.
