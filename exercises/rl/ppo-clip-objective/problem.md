# PPO clipped objective

PPO reuses one batch of rollouts for several gradient steps. To stop the new policy
from drifting too far from the one that collected the data, it clips the probability ratio

$$\rho = \frac{\pi_\text{new}(a \mid s)}{\pi_\text{old}(a \mid s)} = \exp(\log\pi_\text{new} - \log\pi_\text{old})$$

and takes the **pessimistic** (smaller) of the clipped and unclipped surrogate:

$$\ell^\text{pg} = -\min\big(\rho A,\ \text{clip}(\rho, 1-\epsilon, 1+\epsilon)\,A\big).$$

The value head gets the same treatment. With $v_\text{clip} = v_\text{old} + \text{clip}(v - v_\text{old}, -c_v, c_v)$:

$$\ell^\text{v} = \tfrac12 \max\big((v - R)^2,\ (v_\text{clip} - R)^2\big).$$

The total loss is $\overline{\ell^\text{pg}} + c_1\,\overline{\ell^\text{v}} - c_2\,\overline{H}$,
where the bar is a **masked mean** and $H$ is the policy entropy at each position
(subtracting it rewards exploration).

## Task

Write `ppo_loss(logp_new, logp_old, advantages, values, old_values, returns, entropy, mask=None, clip_eps=0.2, vf_clip=0.2, vf_coef=0.5, ent_coef=0.01)`.

- All array arguments have the same shape: `(B,)` for classic RL or `(B, L)` for per-token LLM training.
- `mask`: same shape, 1 for real entries and 0 for padding. `None` means all ones.
  Masked mean: `sum(x * mask) / max(sum(mask), 1)`. Padding entries may hold any finite value; they must not affect the result.
- `vf_clip=None` means no value clipping: $\ell^\text{v} = \tfrac12 (v - R)^2$.

Return `(loss, stats)`: `loss` a Python float and `stats` a dict of Python floats:

| key | value |
|---|---|
| `policy_loss` | masked mean of $\ell^\text{pg}$ |
| `value_loss` | masked mean of $\ell^\text{v}$ |
| `entropy` | masked mean of `entropy` |
| `clip_frac` | masked fraction of entries with $\lvert\rho - 1\rvert > \epsilon$ |
| `approx_kl` | masked mean of $(\rho - 1) - \log\rho$ (always $\ge 0$) |

## Example

```python
>>> lp_old = np.log(np.array([0.5, 0.5, 0.5]))
>>> lp_new = np.log(np.array([0.75, 0.25, 0.75]))   # ratios 1.5, 0.5, 1.5
>>> adv = np.array([1.0, -1.0, -1.0])
>>> z = np.zeros(3)
>>> loss, st = ppo_loss(lp_new, lp_old, adv, z, z, z, z)
>>> round(st["policy_loss"], 6), st["clip_frac"]
(0.366667, 1.0)
```

Per entry: $-\min(1.5, 1.2) = -1.2$; $-\min(-0.5, -0.8) = 0.8$; $-\min(-1.5, -1.2) = 1.5$.
The last one is *not* clipped: when the update made a bad action more likely, PPO keeps the full penalty.

## Constraints

- NumPy only. Do not change the inputs.
