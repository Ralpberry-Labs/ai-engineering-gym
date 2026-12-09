import numpy as np


def ppo_loss(logp_new, logp_old, advantages, values, old_values, returns, entropy,
             mask=None, clip_eps=0.2, vf_clip=0.2, vf_coef=0.5, ent_coef=0.01):
    """Return (loss, stats) for PPO. stats keys: policy_loss, value_loss, entropy, clip_frac, approx_kl."""
    raise NotImplementedError
