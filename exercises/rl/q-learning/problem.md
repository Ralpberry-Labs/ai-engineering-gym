# Tabular Q-learning and SARSA

Value iteration needs the transition table `P`. Real agents don't have it; they only see
transitions `(s, a, r, s', done)` as they act. **Temporal-difference** methods learn a
table `Q[s, a]` from those samples by nudging each entry toward a one-step target:

$$Q(s,a) \leftarrow Q(s,a) + \alpha\,\big(y - Q(s,a)\big)$$

- **Q-learning** (off-policy): $y = r + \gamma \max_{a'} Q(s', a')$.
- **SARSA** (on-policy): $y = r + \gamma\, Q(s', a')$ where $a'$ is the action the agent actually takes next.
- If the transition ended the episode (`done`), there is no future: $y = r$.

## Task

Write four functions. `Q` is a float array of shape `(n_states, n_actions)`.

- `epsilon_greedy(q_row, epsilon, rng)`: call `rng.random()` once; if it is `< epsilon`
  return `int(rng.integers(len(q_row)))`, otherwise `int(np.argmax(q_row))` (ties to the lowest index).
- `q_learning_update(Q, s, a, r, s_next, done, alpha, gamma)`: return a **new** table with the Q-learning update applied to `Q[s, a]`.
- `sarsa_update(Q, s, a, r, s_next, a_next, done, alpha, gamma)`: same, with the SARSA target.
- `train_q_learning(env, n_episodes, alpha, gamma, epsilon, rng)`: start from `Q = zeros((env.n_states, env.n_actions))` and run episodes:

  ```text
  for each episode:
      s = env.reset()
      repeat at most env.max_steps times:
          a = epsilon_greedy(Q[s], epsilon, rng)
          s_next, r, done = env.step(a)
          Q = q_learning_update(Q, s, a, r, s_next, done, alpha, gamma)
          s = s_next
          stop the episode if done
  return Q
  ```

The checks train on a small gridworld (every step costs -1, walls block moves, one dead end)
and then follow `argmax Q` from the start. It must reach the goal along a shortest path.

## Example

```python
>>> Q = np.zeros((3, 2)); Q[2] = [1.0, 4.0]
>>> q_learning_update(Q, 0, 1, -1.0, 2, False, alpha=0.5, gamma=0.9)[0]
array([0.  , 1.3 ])
>>> q_learning_update(Q, 0, 1, -1.0, 2, True, alpha=0.5, gamma=0.9)[0]
array([ 0. , -0.5])
>>> sarsa_update(Q, 0, 1, -1.0, 2, 0, False, alpha=0.5, gamma=0.9)[0]
array([ 0.  , -0.05])
```

## Constraints

- NumPy only. Do not change the caller's `Q`; return an updated copy.
- `env` has `reset() -> s`, `step(a) -> (s_next, reward, done)`, `n_states`, `n_actions`, `max_steps`.
