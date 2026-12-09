import numpy as np


def _masked_mean(x, mask):
    return float(np.sum(x * mask) / max(np.sum(mask), 1.0))


def ppo_loss(logp_new, logp_old, advantages, values, old_values, returns, entropy,
             mask=None, clip_eps=0.2, vf_clip=0.2, vf_coef=0.5, ent_coef=0.01):
    """Return (loss, stats) for PPO. stats keys: policy_loss, value_loss, entropy, clip_frac, approx_kl."""
    f = lambda x: np.asarray(x, dtype=np.float64)
    logp_new, logp_old, adv = f(logp_new), f(logp_old), f(advantages)
    v, v_old, R, ent = f(values), f(old_values), f(returns), f(entropy)
    mask = np.ones_like(adv) if mask is None else f(mask)

    log_ratio = logp_new - logp_old
    ratio = np.exp(log_ratio)
    surr1 = ratio * adv
    surr2 = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg = -np.minimum(surr1, surr2)

    err = (v - R) ** 2
    if vf_clip is not None:
        v_clipped = v_old + np.clip(v - v_old, -vf_clip, vf_clip)
        err = np.maximum(err, (v_clipped - R) ** 2)
    vl = 0.5 * err

    stats = {
        "policy_loss": _masked_mean(pg, mask),
        "value_loss": _masked_mean(vl, mask),
        "entropy": _masked_mean(ent, mask),
        "clip_frac": _masked_mean((np.abs(ratio - 1.0) > clip_eps).astype(np.float64), mask),
        "approx_kl": _masked_mean((ratio - 1.0) - log_ratio, mask),
    }
    loss = stats["policy_loss"] + vf_coef * stats["value_loss"] - ent_coef * stats["entropy"]
    return float(loss), stats
