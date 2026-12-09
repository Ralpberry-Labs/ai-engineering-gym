import numpy as np


def policy_evaluation(P, R, policy, gamma, tol=1e-10, max_iter=10_000):
    """Values (S,) of the deterministic policy (S,) ints. P: (S, A, S), R: (S, A)."""
    raise NotImplementedError


def value_iteration(P, R, gamma, tol=1e-10, max_iter=10_000):
    """Return (V (S,) float, policy (S,) int) for the optimal policy."""
    raise NotImplementedError
