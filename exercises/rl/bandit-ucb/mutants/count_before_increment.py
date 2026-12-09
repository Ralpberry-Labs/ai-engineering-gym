import numpy as np


def epsilon_greedy(q, epsilon, rng):
    """One rng.random() draw; < epsilon -> rng.integers(len(q)); else argmax q (lowest index on ties)."""
    if rng.random() < epsilon:
        return int(rng.integers(len(q)))
    return int(np.argmax(q))  # argmax returns the first max


def ucb1(q, counts, c=np.sqrt(2)):
    """First untried arm, else argmax q + c * sqrt(ln(sum counts) / counts)."""
    counts = np.asarray(counts)
    untried = np.flatnonzero(counts == 0)
    if untried.size:
        return int(untried[0])
    t = counts.sum()
    bonus = c * np.sqrt(np.log(t) / counts)
    return int(np.argmax(np.asarray(q, dtype=float) + bonus))


def update_estimate(q, counts, arm, reward, alpha=None):
    """Return (new_q, new_counts): sample-average update, or constant step alpha."""
    q = np.array(q, dtype=np.float64)
    counts = np.array(counts, dtype=np.int64)
    counts[arm] += 1
    step = 1.0 / (counts[arm] - 1) if alpha is None else alpha
    q[arm] += step * (reward - q[arm])
    return q, counts
