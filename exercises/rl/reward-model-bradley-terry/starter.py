import numpy as np


def bradley_terry_loss(r_chosen, r_rejected, margin=0.0):
    """Return (loss, d_chosen (B,), d_rejected (B,), accuracy) for -log sigmoid(r_c - r_r - margin)."""
    raise NotImplementedError
