import numpy as np


def _q_values(P, R, V, gamma):
    # Q[s, a] = R[s, a] + gamma * sum_s2 P[s, a, s2] * V[s2]
    return R + gamma * np.einsum("ijk,i->ij", P, V)


def policy_evaluation(P, R, policy, gamma, tol=1e-10, max_iter=10_000):
    """Values (S,) of the deterministic policy (S,) ints. P: (S, A, S), R: (S, A)."""
    P = np.asarray(P, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    rows = np.arange(R.shape[0])
    V = np.zeros(R.shape[0])
    for _ in range(max_iter):
        V_new = _q_values(P, R, V, gamma)[rows, policy]
        delta = np.max(np.abs(V_new - V))
        V = V_new
        if delta < tol:
            break
    return V


def value_iteration(P, R, gamma, tol=1e-10, max_iter=10_000):
    """Return (V (S,) float, policy (S,) int) for the optimal policy."""
    P = np.asarray(P, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    V = np.zeros(R.shape[0])
    for _ in range(max_iter):
        V_new = _q_values(P, R, V, gamma).max(axis=1)
        delta = np.max(np.abs(V_new - V))
        V = V_new
        if delta < tol:
            break
    policy = np.argmax(_q_values(P, R, V, gamma), axis=1)
    return V, policy.astype(np.int64)
