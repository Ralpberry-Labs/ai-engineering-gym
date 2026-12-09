import itertools
import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _two_state():
    P = np.zeros((2, 2, 2))
    P[0, 0, 0] = 1
    P[0, 1, 1] = 1
    P[1, :, 1] = 1
    R = np.array([[1.0, 0.0], [2.0, 2.0]])
    return P, R


def _random_mdp(seed, S=5, A=3):
    rng = np.random.default_rng(seed)
    P = rng.random((S, A, S)) ** 3
    P /= P.sum(axis=2, keepdims=True)
    R = rng.normal(size=(S, A))
    return P, R


def _exact_v(P, R, pi, g):
    S = len(pi)
    Pp = P[np.arange(S), pi]
    Rp = R[np.arange(S), pi]
    return np.linalg.solve(np.eye(S) - g * Pp, Rp)


def test_two_state_example(m):
    """matches the hand-solved two-state MDP"""
    P, R = _two_state()
    V, pi = m.value_iteration(P, R, 0.9)
    close(V, np.array([18.0, 20.0]), rtol=1e-6, what="V*")
    check(np.array_equal(np.asarray(pi), [1, 0]), f"policy should be [1, 0], got {pi}")
    close(m.policy_evaluation(P, R, np.array([0, 0]), 0.9), np.array([10.0, 20.0]),
          rtol=1e-6, what="V of the stay-forever policy")


def test_policy_evaluation(m):
    """policy_evaluation matches the exact linear solve"""
    P, R = _random_mdp(0)
    for pi in (np.array([0, 1, 2, 0, 1]), np.array([2, 2, 2, 2, 2])):
        got = m.policy_evaluation(P, R, pi, 0.9)
        same_shape(got, (5,), what="V")
        close(got, _exact_v(P, R, pi, 0.9), rtol=1e-6, atol=1e-6, what=f"V for policy {pi}")


def test_optimal_values(m):
    """value_iteration beats or ties every deterministic policy"""
    P, R = _random_mdp(1, S=4, A=3)
    best = np.full(4, -np.inf)
    for pi in itertools.product(range(3), repeat=4):
        best = np.maximum(best, _exact_v(P, R, np.array(pi), 0.8))
    V, pi = m.value_iteration(P, R, 0.8)
    close(V, best, rtol=1e-6, atol=1e-6, what="V* vs brute force over all 81 policies")


def test_greedy_policy_is_optimal(m):
    """the returned policy achieves V*"""
    P, R = _random_mdp(2, S=6, A=4)
    V, pi = m.value_iteration(P, R, 0.95)
    pi = np.asarray(pi)
    same_shape(pi, (6,), what="policy")
    check(np.issubdtype(pi.dtype, np.integer), f"policy must be ints, got {pi.dtype}")
    close(_exact_v(P, R, pi, 0.95), V, rtol=1e-5, atol=1e-5, what="value of your policy vs your V")


def test_gamma_zero(m):
    """gamma=0 is one-step greedy on R, ties to the lowest action"""
    P, _ = _random_mdp(3, S=3, A=3)
    R = np.array([[1.0, 3.0, 3.0], [0.0, -1.0, 0.0], [5.0, 4.0, 2.0]])
    V, pi = m.value_iteration(P, R, 0.0)
    close(V, np.array([3.0, 0.0, 5.0]), what="V with gamma=0")
    check(np.array_equal(np.asarray(pi), [1, 0, 0]), f"policy should be [1, 0, 0], got {pi}")


def test_corridor(m):
    """a corridor MDP learns to walk to the goal"""
    S = 6  # states 0..5, goal 5 is absorbing; action 0 = left, 1 = right; -1 per step
    P = np.zeros((S, 2, S))
    R = np.full((S, 2), -1.0)
    for s in range(S - 1):
        P[s, 0, max(s - 1, 0)] = 1
        P[s, 1, s + 1] = 1
    P[S - 1, :, S - 1] = 1
    R[S - 1] = 0.0
    V, pi = m.value_iteration(P, R, 0.9)
    want = np.array([-(1 - 0.9 ** k) / 0.1 for k in range(S - 1, -1, -1)])
    close(V, want, rtol=1e-6, what="V in the corridor")
    check(np.all(np.asarray(pi)[:-1] == 1), f"every non-goal state should go right; got {pi}")


def test_inputs_untouched(m):
    """does not modify P, R or the policy"""
    P, R = _random_mdp(4)
    unchanged(lambda a, b: m.value_iteration(a, b, 0.9), P, R)
    unchanged(lambda a, b, c: m.policy_evaluation(a, b, c, 0.9), P, R, np.array([0, 1, 2, 1, 0]))
