import numpy as np


def group_advantages(rewards, group_size, eps=1e-4, scale=True):
    """(B,) rewards in contiguous groups -> (B,) group-normalized advantages."""
    raise NotImplementedError


def k3_kl(logp, ref_logp, mask=None):
    """Per-token k3 = exp(r) - r - 1 with r = ref_logp - logp; 0 where mask == 0."""
    raise NotImplementedError
