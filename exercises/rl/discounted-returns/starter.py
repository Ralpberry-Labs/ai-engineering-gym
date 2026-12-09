import numpy as np


def discounted_returns(rewards, dones, gamma, last_value=None):
    """Discounted returns, shape like rewards (float64).

    rewards: (T,) or (T, N). dones: bool, same shape; True = episode ended after that step.
    last_value: None, scalar or (N,): value estimate of the state after the last step.
    """
    raise NotImplementedError
