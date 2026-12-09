import numpy as np


def _log_sigmoid(x):
    return np.log(1.0 / (1.0 + np.exp(-x)))


def _sigmoid(x):
    return np.exp(_log_sigmoid(x))


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1, label_smoothing=0.0):
    """Return dict: loss, chosen_rewards, rejected_rewards, grad_chosen, grad_rejected."""
    f = lambda x: np.asarray(x, dtype=np.float64)
    pc, pr, rc, rr = f(policy_chosen), f(policy_rejected), f(ref_chosen), f(ref_rejected)
    B = pc.shape[0]
    eps = label_smoothing

    z = beta * ((pc - pr) - (rc - rr))
    per_pair = -(1.0 - eps) * _log_sigmoid(z) - eps * _log_sigmoid(-z)

    # d per_pair / dz = -(1 - eps) * sigmoid(-z) + eps * sigmoid(z)
    dz = (-(1.0 - eps) * _sigmoid(-z) + eps * _sigmoid(z)) / B
    return {
        "loss": float(np.mean(per_pair)),
        "chosen_rewards": beta * (pc - rc),
        "rejected_rewards": beta * (pr - rr),
        "grad_chosen": beta * dz,
        "grad_rejected": -beta * dz,
    }
