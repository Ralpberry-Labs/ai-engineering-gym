import numpy as np


def kl_shaped_rewards(logp, ref_logp, mask, scores, kl_coef=0.1):
    """Return (rewards (B, L), kl (B, L)): -kl_coef * kl on real tokens, score on the last real token."""
    raise NotImplementedError
