Start from `log_ratio = logp_new - logp_old` and `ratio = np.exp(log_ratio)`. Work with log-probs; never divide probabilities.
---
Policy term: `-np.minimum(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A)`. The `minimum` (pessimism) is the whole trick: it is what makes the clip only remove incentive, never add it. The value term mirrors it with `np.maximum` of squared errors.
---
Write one helper `masked_mean(x, mask) = sum(x * mask) / max(sum(mask), 1)` and use it for every term and stat, so padding is ignored everywhere. Then `loss = pg + vf_coef * vl - ent_coef * entropy`.
