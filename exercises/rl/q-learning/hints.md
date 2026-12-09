Both updates are the same line with different targets: `Q[s, a] += alpha * (target - Q[s, a])`. Copy first with `Q = np.array(Q, dtype=float)` so the caller's table is untouched.
---
The target is `r + gamma * future`. For Q-learning `future = Q[s_next].max()`, for SARSA `future = Q[s_next, a_next]`, and for a done transition `future = 0`.
---
The training loop is just the pseudocode in the problem. Make sure `s = s_next` happens every step and the inner loop breaks on `done`, or the agent keeps stepping from the goal.
