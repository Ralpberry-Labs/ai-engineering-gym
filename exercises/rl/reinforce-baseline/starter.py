import numpy as np


def reinforce_loss(logits, actions, returns, normalize=True, eps=1e-8):
    """REINFORCE loss with a mean baseline. Return (loss float, dlogits (B, K))."""
    raise NotImplementedError
