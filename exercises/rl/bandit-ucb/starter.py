import numpy as np


def epsilon_greedy(q, epsilon, rng):
    """One rng.random() draw; < epsilon -> rng.integers(len(q)); else argmax q (lowest index on ties)."""
    raise NotImplementedError


def ucb1(q, counts, c=np.sqrt(2)):
    """First untried arm, else argmax q + c * sqrt(ln(sum counts) / counts)."""
    raise NotImplementedError


def update_estimate(q, counts, arm, reward, alpha=None):
    """Return (new_q, new_counts): sample-average update, or constant step alpha."""
    raise NotImplementedError
