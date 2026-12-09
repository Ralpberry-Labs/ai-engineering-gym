import numpy as np


def gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """Return (advantages, returns), each shaped like rewards.

    rewards, values, dones: (T,) or (T, N). last_value: scalar or (N,).
    """
    raise NotImplementedError
