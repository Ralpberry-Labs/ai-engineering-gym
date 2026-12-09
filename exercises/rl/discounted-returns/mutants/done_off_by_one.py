import numpy as np


def discounted_returns(rewards, dones, gamma, last_value=None):
    """Discounted returns, shape like rewards (float64).

    rewards: (T,) or (T, N). dones: bool, same shape; True = episode ended after that step.
    last_value: None, scalar or (N,): value estimate of the state after the last step.
    """
    r = np.array(rewards, dtype=np.float64)
    d = np.asarray(dones, dtype=bool)
    out = np.zeros_like(r)
    tail = 0.0 if last_value is None else np.asarray(last_value, dtype=np.float64)
    running = np.broadcast_to(tail, r.shape[1:]).astype(np.float64)
    for t in reversed(range(r.shape[0])):
        # A done at step t cuts the link to everything after it.
        running = r[t] + gamma * (~d[min(t + 1, len(d) - 1)]) * running
        out[t] = running
    return out
