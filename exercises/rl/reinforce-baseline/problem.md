# REINFORCE with a baseline

A softmax policy turns logits into action probabilities $\pi(a) = \text{softmax}(z)_a$.
REINFORCE makes good actions more likely in proportion to how good they turned out:

$$\mathcal{L} = -\frac{1}{B} \sum_{i=1}^{B} A_i \, \log \pi(a_i \mid z_i)$$

Using the raw return as $A_i$ works in theory but is very noisy. Two standard fixes:

1. **Baseline.** Subtract the batch mean: $A_i = G_i - \bar G$. Actions that did better than average are pushed up, worse ones down.
2. **Normalize.** Divide by the batch std (population std, `ddof=0`) plus a small `eps`, so the step size does not depend on the reward scale.

The advantages are constants: no gradient flows through them.
The gradient of the loss with respect to the logits has a closed form:

$$\frac{\partial \mathcal{L}}{\partial z_i} = -\frac{A_i}{B}\,\big(\text{onehot}(a_i) - \pi(\cdot \mid z_i)\big).$$

## Task

Write `reinforce_loss(logits, actions, returns, normalize=True, eps=1e-8)` that returns `(loss, dlogits)`.

- `logits`: float array `(B, K)`. `actions`: int array `(B,)`. `returns`: float array `(B,)`.
- Advantages: `A = returns - returns.mean()`, then if `normalize`, `A = A / (A.std() + eps)`.
- `loss`: Python float. `dlogits`: float64 array `(B, K)`.
- The log-probabilities must stay finite for logits in the thousands.
- With `B = 1` the advantage is 0, so the loss is 0 and the gradient is all zeros.

Do not change the inputs.

## Example

```python
>>> logits = np.array([[0.0, 0.0], [0.0, 0.0]])
>>> loss, d = reinforce_loss(logits, np.array([0, 1]), np.array([3.0, 1.0]), normalize=False)
>>> loss == 0
True
>>> d
array([[-0.25,  0.25],
       [-0.25,  0.25]])
```

The loss is 0 here because the two terms cancel ($\log 0.5 \cdot (+1)$ and $\log 0.5 \cdot (-1)$),
but the gradient is not: lowering the loss means raising action 0, which earned more.

## Constraints

- NumPy only. Compute log-softmax with the max shift.
