import numpy as np


def epsilon_greedy(q_row, epsilon, rng):
    """One rng.random() draw; < epsilon -> rng.integers(len(q_row)); else argmax."""
    raise NotImplementedError


def q_learning_update(Q, s, a, r, s_next, done, alpha, gamma):
    """Return a new Q with Q[s, a] moved toward r + gamma * max Q[s_next] (just r if done)."""
    raise NotImplementedError


def sarsa_update(Q, s, a, r, s_next, a_next, done, alpha, gamma):
    """Return a new Q with Q[s, a] moved toward r + gamma * Q[s_next, a_next] (just r if done)."""
    raise NotImplementedError


def train_q_learning(env, n_episodes, alpha, gamma, epsilon, rng):
    """Run epsilon-greedy Q-learning episodes from a zero table; return Q."""
    raise NotImplementedError
