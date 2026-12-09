import numpy as np


def gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """Return (advantages, returns), each shaped like rewards.

    rewards, values, dones: (T,) or (T, N). last_value: scalar or (N,).
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    live = 1.0 - np.asarray(dones, dtype=np.float64)
    T = r.shape[0]
    adv = np.zeros_like(r)
    next_value = np.broadcast_to(np.asarray(last_value, dtype=np.float64), r.shape[1:])
    running = np.zeros(r.shape[1:])
    for t in reversed(range(T)):
        delta = r[t] + gamma * live[t] * next_value - v[t]
        running = delta + gamma * lam * live[t] * running
        adv[t] = running
        next_value = v[t]
    returns = adv - v
    return adv, returns
