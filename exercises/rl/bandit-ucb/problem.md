# Bandits: epsilon-greedy, UCB1 and running means

A multi-armed bandit has `K` arms. Each pull of arm `a` returns a random reward
with an unknown mean. You keep an estimate `q[a]` of each mean and a count
`counts[a]` of pulls, and you must choose which arm to pull next.
Pull only the best-looking arm and you may never find the real best one.
Explore too much and you waste pulls. This is the smallest version of the
explore/exploit problem every RL agent faces.

## Task

Write three functions. Randomness is passed in as `rng` so runs are reproducible.

**`epsilon_greedy(q, epsilon, rng)`** returns an arm index (Python `int`).

- Call `rng.random()` exactly once.
- If that draw is `< epsilon`, explore: return `int(rng.integers(len(q)))` (call it exactly once).
- Otherwise exploit: return the arm with the highest `q`. Break ties by the lowest index.

**`ucb1(q, counts, c=np.sqrt(2))`** returns an arm index (`int`).

- If any arm has `counts[a] == 0`, return the first such arm.
- Otherwise, with $t = \sum_a \text{counts}[a]$, return
  $\arg\max_a \; q_a + c\sqrt{\ln t \,/\, \text{counts}_a}$, ties to the lowest index.

**`update_estimate(q, counts, arm, reward, alpha=None)`** returns `(new_q, new_counts)`.

- `new_counts[arm] = counts[arm] + 1`.
- If `alpha is None`, keep the exact sample mean: `q[arm] += (reward - q[arm]) / new_counts[arm]`.
- Otherwise use a constant step size: `q[arm] += alpha * (reward - q[arm])`.
- Return new arrays (float64 `q`, int `counts`). Do not change the inputs.

## Example

```python
>>> q, n = np.zeros(3), np.zeros(3, dtype=int)
>>> q, n = update_estimate(q, n, 1, 4.0)
>>> q, n = update_estimate(q, n, 1, 2.0)
>>> q, n
(array([0., 3., 0.]), array([0, 2, 0]))
>>> ucb1(np.array([1.0, 0.5]), np.array([10, 2]))
1
```

UCB1 picks arm 1: its bonus $\sqrt{2\ln 12 / 2} \approx 1.58$ beats arm 0's $0.70$ by more than the 0.5 gap in means.

## Constraints

- NumPy only. `rng` behaves like `np.random.Generator` (`random()`, `integers(n)`).
- Return plain Python `int` arm indices.
