# GRPO group advantages and k3 KL

GRPO (Group Relative Policy Optimization, used to train DeepSeek-R1-style reasoning models)
drops PPO's value model. For each prompt it samples a **group** of $G$ completions, scores them,
and uses the group itself as the baseline:

$$A_i = \frac{r_i - \text{mean}(r_\text{group})}{\text{std}(r_\text{group}) + \epsilon}.$$

A completion is rewarded for being better than its siblings on the *same* prompt, so hard and easy
prompts are on the same footing. Every token of completion $i$ gets the same advantage $A_i$.

GRPO also keeps the policy near a reference model with a per-token KL penalty. It uses the
**k3** estimator, which is never negative and is 0 only when the two models agree:

$$k_3 = e^{\,\rho} - \rho - 1, \qquad \rho = \log\pi_\text{ref}(t) - \log\pi(t).$$

## Task

**`group_advantages(rewards, group_size, eps=1e-4, scale=True)`**

- `rewards`: float array `(B,)` with `B = n_prompts * group_size`. Completions of the same prompt are contiguous:
  indices `0..G-1` are prompt 0, `G..2G-1` prompt 1, and so on.
- Subtract each group's mean. If `scale`, divide by that group's **sample** standard deviation (`ddof=1`) plus `eps`.
  `scale=False` only centers (the "Dr. GRPO" variant).
- Return float64 `(B,)`.
- Raise `ValueError` if `group_size < 2` or `B` is not a multiple of `group_size`.

**`k3_kl(logp, ref_logp, mask=None)`**

- `logp`, `ref_logp`: float arrays `(B, L)` of per-token log-probs for the sampled tokens. `mask`: `(B, L)` of 0/1, or `None` for all ones.
- Return float64 `(B, L)`: $k_3$ per token, and exactly `0.0` where `mask == 0` (even if the padding holds junk).

Do not change the inputs.

## Example

```python
>>> group_advantages(np.array([1.0, 0.0, 0.0, 1.0,  5.0, 5.0, 5.0, 5.0]), group_size=4).round(4)
array([ 0.8659, -0.8659, -0.8659,  0.8659,  0.    ,  0.    ,  0.    ,  0.    ])
>>> k3_kl(np.array([[-1.0, -2.0]]), np.array([[-1.0, -1.0]])).round(6)
array([[0.      , 0.718282]])
```

The second group got the same reward on every completion, so it carries no learning signal.

## Constraints

- NumPy only.
