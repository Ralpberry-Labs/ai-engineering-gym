import numpy as np


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1, label_smoothing=0.0):
    """Return dict: loss, chosen_rewards, rejected_rewards, grad_chosen, grad_rejected."""
    raise NotImplementedError
