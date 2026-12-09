import numpy as np
import support
from aigym.harness import check, close, unchanged


class ScriptedRng:
    def __init__(self, randoms, ints=()):
        self.randoms, self.ints, self.calls = list(randoms), list(ints), []

    def random(self):
        self.calls.append("random")
        return self.randoms.pop(0)

    def integers(self, n):
        self.calls.append(f"integers({n})")
        return self.ints.pop(0)


def _q():
    Q = np.zeros((3, 2))
    Q[2] = [1.0, 4.0]
    Q[1] = [2.0, -3.0]
    return Q


def test_q_learning_step(m):
    """Q-learning moves Q[s, a] toward r + gamma * max Q[s']"""
    got = m.q_learning_update(_q(), 0, 1, -1.0, 2, False, alpha=0.5, gamma=0.9)
    want = _q()
    want[0, 1] = 0.5 * (-1.0 + 0.9 * 4.0)
    close(got, want, what="Q after one update")


def test_terminal_target(m):
    """a done transition uses target = r, no bootstrap"""
    got = m.q_learning_update(_q(), 0, 1, -1.0, 2, True, alpha=0.5, gamma=0.9)
    close(got[0, 1], -0.5, what="Q[0, 1] after a terminal transition")
    got = m.sarsa_update(_q(), 1, 0, 3.0, 2, 1, True, alpha=1.0, gamma=0.9)
    close(got[1, 0], 3.0, what="SARSA Q[1, 0] after a terminal transition")


def test_sarsa_uses_next_action(m):
    """SARSA bootstraps from the action actually taken next"""
    got = m.sarsa_update(_q(), 0, 1, -1.0, 2, 0, False, alpha=0.5, gamma=0.9)
    close(got[0, 1], 0.5 * (-1.0 + 0.9 * 1.0), what="SARSA Q[0, 1] with a_next=0")
    got = m.sarsa_update(_q(), 0, 0, 0.0, 1, 1, False, alpha=0.5, gamma=0.9)
    close(got[0, 0], 0.5 * (0.9 * -3.0), what="SARSA Q[0, 0] with a_next=1")


def test_epsilon_greedy(m):
    """epsilon-greedy draws once and explores only below epsilon"""
    rng = ScriptedRng([0.7])
    check(m.epsilon_greedy(np.array([0.0, 2.0, 2.0]), 0.2, rng) == 1, "greedy pick should be arm 1 (first max)")
    check(rng.calls == ["random"], f"rng calls were {rng.calls}")
    rng = ScriptedRng([0.1], [0])
    check(m.epsilon_greedy(np.array([0.0, 2.0, 2.0]), 0.2, rng) == 0, "draw 0.1 < 0.2 should explore")
    check(rng.calls == ["random", "integers(3)"], f"rng calls were {rng.calls}")


def test_returns_copy(m):
    """updates return a new table and leave Q alone"""
    unchanged(lambda Q: m.q_learning_update(Q, 0, 1, 1.0, 2, False, 0.5, 0.9), _q(), what="Q")
    unchanged(lambda Q: m.sarsa_update(Q, 0, 1, 1.0, 2, 0, False, 0.5, 0.9), _q(), what="Q")


def test_random_updates(m):
    """a stream of random updates matches the reference"""
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(5, 3))
    ref = Q.copy()
    for _ in range(50):
        s, a, s2 = rng.integers(5), rng.integers(3), rng.integers(5)
        r, done = float(rng.normal()), bool(rng.random() < 0.2)
        Q = m.q_learning_update(Q, s, a, r, s2, done, 0.3, 0.95)
        y = r + (0.0 if done else 0.95 * ref[s2].max())
        ref[s, a] += 0.3 * (y - ref[s, a])
    close(Q, ref, what="Q after 50 random updates")


def test_gridworld_shortest_path(m):
    """trained greedy policy walks a shortest path to the goal"""
    env = support.GridWorld()
    Q = m.train_q_learning(env, 300, alpha=0.5, gamma=0.95, epsilon=0.1,
                           rng=np.random.default_rng(0))
    check(np.shape(Q) == (env.n_states, env.n_actions), f"Q shape {np.shape(Q)}")
    s, steps = env.reset(), 0
    while s != env.goal and steps < 50:
        s, _, _ = env.step(int(np.argmax(Q[s])))
        steps += 1
    best = env.shortest_path_length()
    check(s == env.goal, "greedy policy never reaches the goal (check the target uses Q[s_next])")
    check(steps == best, f"greedy path takes {steps} steps; the shortest takes {best}")
