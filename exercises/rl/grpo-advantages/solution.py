import numpy as np


def group_advantages(rewards, group_size, eps=1e-4, scale=True):
    """(B,) rewards in contiguous groups -> (B,) group-normalized advantages."""
    r = np.asarray(rewards, dtype=np.float64)
    if group_size < 2 or r.shape[0] % group_size != 0:
        raise ValueError(f"need group_size >= 2 dividing {r.shape[0]}, got {group_size}")
    g = r.reshape(-1, group_size)
    adv = g - g.mean(axis=1, keepdims=True)
    if scale:
        adv = adv / (g.std(axis=1, ddof=1, keepdims=True) + eps)
    return adv.reshape(-1)


def k3_kl(logp, ref_logp, mask=None):
    """Per-token k3 = exp(r) - r - 1 with r = ref_logp - logp; 0 where mask == 0."""
    lp = np.asarray(logp, dtype=np.float64)
    ref = np.asarray(ref_logp, dtype=np.float64)
    r = ref - lp
    kl = np.expm1(r) - r  # exp(r) - 1 - r, accurate when r is tiny
    if mask is not None:
        kl = np.where(np.asarray(mask) > 0, kl, 0.0)
    return kl
