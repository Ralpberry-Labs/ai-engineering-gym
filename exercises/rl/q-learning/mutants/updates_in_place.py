import numpy as np


def epsilon_greedy(q_row, epsilon, rng):
    """One rng.random() draw; < epsilon -> rng.integers(len(q_row)); else argmax."""
    if rng.random() < epsilon:
        return int(rng.integers(len(q_row)))
    return int(np.argmax(q_row))


def _td_step(Q, s, a, target, alpha):
    Q = np.asarray(Q, dtype=np.float64)
    Q[s, a] += alpha * (target - Q[s, a])
    return Q


def q_learning_update(Q, s, a, r, s_next, done, alpha, gamma):
    """Return a new Q with Q[s, a] moved toward r + gamma * max Q[s_next] (just r if done)."""
    future = 0.0 if done else np.max(Q[s_next])
    return _td_step(Q, s, a, r + gamma * future, alpha)


def sarsa_update(Q, s, a, r, s_next, a_next, done, alpha, gamma):
    """Return a new Q with Q[s, a] moved toward r + gamma * Q[s_next, a_next] (just r if done)."""
    future = 0.0 if done else Q[s_next, a_next]
    return _td_step(Q, s, a, r + gamma * future, alpha)


def train_q_learning(env, n_episodes, alpha, gamma, epsilon, rng):
    """Run epsilon-greedy Q-learning episodes from a zero table; return Q."""
    Q = np.zeros((env.n_states, env.n_actions))
    for _ in range(n_episodes):
        s = env.reset()
        for _ in range(env.max_steps):
            a = epsilon_greedy(Q[s], epsilon, rng)
            s_next, r, done = env.step(a)
            Q = q_learning_update(Q, s, a, r, s_next, done, alpha, gamma)
            s = s_next
            if done:
                break
    return Q
