# KL-shaped token rewards for RLHF

In PPO-based RLHF the reward model gives **one score per completion**, but PPO wants a reward
**per token**. The standard recipe (InstructGPT, TRL) builds token rewards from two parts:

1. A KL penalty on every generated token, to keep the policy close to the reference (SFT) model:
   $\;-\beta\,(\log\pi(t) - \log\pi_\text{ref}(t))$.
2. The reward-model score, added only at the **last real token** of the completion.

$$\text{reward}_{b,t} = -\beta\,\text{kl}_{b,t} + \mathbb{1}[t = \text{last}_b]\cdot\text{score}_b, \qquad \text{kl}_{b,t} = \log\pi_{b,t} - \log\pi^\text{ref}_{b,t}.$$

Completions have different lengths, so the batch is padded and a mask marks the real tokens.
Padding can be on the right (`[1, 1, 1, 0, 0]`) or on the left (`[0, 0, 1, 1, 1]`).

## Task

Write `kl_shaped_rewards(logp, ref_logp, mask, scores, kl_coef=0.1)` that returns `(rewards, kl)`.

- `logp`, `ref_logp`: float arrays `(B, L)`: per-token log-probs of the generated tokens under the policy and the reference.
- `mask`: `(B, L)` of 0/1; the 1s of each row are one contiguous run.
- `scores`: float array `(B,)` from the reward model. `kl_coef`: the $\beta$ above.
- `kl`: float64 `(B, L)`, `logp - ref_logp` on real tokens and exactly `0.0` on padding.
- `rewards`: float64 `(B, L)`, `-kl_coef * kl`, plus `scores[b]` at the last position where `mask[b] == 1`.
  Padding is exactly `0.0`. A row with no real tokens is all zeros (its score is dropped).

Padding entries of `logp` / `ref_logp` may hold any value, even `-inf`. Do not change the inputs.

## Example

```python
>>> logp     = np.array([[-1.0, -2.0, -1.5, 0.0]])
>>> ref_logp = np.array([[-1.5, -2.0, -1.0, 0.0]])
>>> mask     = np.array([[1, 1, 1, 0]])
>>> rewards, kl = kl_shaped_rewards(logp, ref_logp, mask, np.array([2.0]), kl_coef=0.1)
>>> kl
array([[ 0.5,  0. , -0.5,  0. ]])
>>> rewards
array([[-0.05,  0.  ,  2.05,  0.  ]])
```

## Constraints

- NumPy only. Vectorize over the batch (no Python loop over rows needed).
