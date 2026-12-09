import numpy as np


def kl_shaped_rewards(logp, ref_logp, mask, scores, kl_coef=0.1):
    """Return (rewards (B, L), kl (B, L)): -kl_coef * kl on real tokens, score on the last real token."""
    lp = np.asarray(logp, dtype=np.float64)
    ref = np.asarray(ref_logp, dtype=np.float64)
    real = np.asarray(mask) > 0
    scores = np.asarray(scores, dtype=np.float64)
    B, L = real.shape

    # np.where (not multiplication) so junk like -inf in the padding cannot leak in.
    kl = np.where(real, lp - ref, 0.0)
    rewards = -kl_coef * (lp - ref)

    has_tokens = real.any(axis=1)
    last = L - 1 - np.argmax(real[:, ::-1], axis=1)  # last True in each row
    rows = np.flatnonzero(has_tokens)
    rewards[rows, last[rows]] += scores[rows]
    return rewards, kl
