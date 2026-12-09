# Direct preference optimization (DPO) loss

DPO trains a policy straight from preference pairs, with no separate reward model and no PPO loop.
Its trick: the reward is *implicit* in how much the policy has moved away from a frozen reference model.

For a pair (chosen $y_c$, rejected $y_r$) of the same prompt, let each log-prob be the
**summed** log-probability of the response tokens. Define

$$\hat r_c = \beta\,(\log\pi(y_c) - \log\pi_\text{ref}(y_c)), \qquad
\hat r_r = \beta\,(\log\pi(y_r) - \log\pi_\text{ref}(y_r)), \qquad z = \hat r_c - \hat r_r.$$

The DPO loss is the Bradley-Terry loss on these implicit rewards. With label smoothing $\varepsilon$
(the chance a label is flipped), each pair costs

$$\ell = -(1 - \varepsilon)\log\sigma(z) - \varepsilon \log\sigma(-z),$$

and the loss is the mean over the batch.

## Task

Write `dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1, label_smoothing=0.0)`.

- All four inputs: float arrays `(B,)` of summed response log-probs.
- Return a dict:
  - `"loss"`: Python float, the mean of $\ell$.
  - `"chosen_rewards"`, `"rejected_rewards"`: float64 `(B,)`, $\hat r_c$ and $\hat r_r$.
  - `"grad_chosen"`, `"grad_rejected"`: float64 `(B,)`, the gradient of `loss` with respect to
    `policy_chosen` and `policy_rejected` (the reference is frozen).
- Use a stable $\log\sigma$: `log_sigmoid(x) = -np.logaddexp(0, -x)`. Results must stay finite when $|z|$ is in the thousands.

Do not change the inputs.

## Example

```python
>>> out = dpo_loss(np.array([-10.0]), np.array([-12.0]), np.array([-11.0]), np.array([-11.0]), beta=0.5)
>>> out["chosen_rewards"], out["rejected_rewards"]
(array([0.5]), array([-0.5]))
>>> round(out["loss"], 6)
0.313262
```

The policy raised the chosen answer by 1 nat and lowered the rejected one by 1 nat relative to
the reference, so $z = 0.5 \cdot 1 - 0.5 \cdot (-1) = 1$ and the loss is $\log(1 + e^{-1})$.

## Constraints

- NumPy only. Derive the gradient by hand: $\tfrac{d}{dz}\big[-\log\sigma(z)\big] = -\sigma(-z)$.
