Compute the KL term with `np.where(mask > 0, logp - ref_logp, 0.0)`. Multiplying by the mask is not enough: `-inf * 0` is `nan`.
---
The rewards start as `-kl_coef * kl`. The hard part is finding the last real token of each row. `mask.sum(axis=1) - 1` only works when padding is on the right.
---
Reverse each row and find the first 1: `last = L - 1 - np.argmax(mask[:, ::-1], axis=1)`. `argmax` returns 0 for an all-zero row, so skip rows where `mask.any(axis=1)` is False. Then `rewards[rows, last[rows]] += scores[rows]`.
