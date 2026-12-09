import numpy as np


def _sigmoid(x):
    # Stable for large |x|: exp only ever sees a non-positive number.
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def bradley_terry_loss(r_chosen, r_rejected, margin=0.0):
    """Return (loss, d_chosen (B,), d_rejected (B,), accuracy) for -log sigmoid(r_c - r_r - margin)."""
    rc = np.asarray(r_chosen, dtype=np.float64)
    rr = np.asarray(r_rejected, dtype=np.float64)
    B = rc.shape[0]
    x = rc - rr - margin
    loss = np.mean(np.logaddexp(0.0, -x))  # -log sigmoid(x)
    g = _sigmoid(-x) / B
    accuracy = float(np.mean(rc >= rr))
    return float(loss), -g, g, accuracy
