# Policy evaluation and value iteration

A finite MDP has `S` states and `A` actions, given as two arrays:

- `P[s, a, s2]`: probability of landing in state `s2` after taking action `a` in state `s`. Each `P[s, a]` sums to 1.
- `R[s, a]`: expected immediate reward for taking `a` in `s`.

Terminal states are written as absorbing states: they loop to themselves with reward 0.

The action value of a state-value table `V` is

$$Q(s, a) = R(s, a) + \gamma \sum_{s'} P(s, a, s')\, V(s').$$

## Task

**`policy_evaluation(P, R, policy, gamma, tol=1e-10, max_iter=10_000)`**

`policy` is an int array of shape `(S,)`: the action taken in each state.
Return `V` of shape `(S,)`, the expected discounted return of following that policy.
Repeat $V(s) \leftarrow Q(s, \pi(s))$ from `V = 0` until the largest change in a sweep is `< tol`
(or `max_iter` sweeps have run).

**`value_iteration(P, R, gamma, tol=1e-10, max_iter=10_000)`**

Repeat $V(s) \leftarrow \max_a Q(s, a)$ from `V = 0` until the largest change is `< tol`.
Return `(V, policy)`: `V` float64 of shape `(S,)`, and `policy` an int array of shape `(S,)`
holding $\arg\max_a Q(s, a)$ computed from the final `V`, ties to the lowest action index.

Use $0 \le \gamma < 1$. Do not change the inputs.

## Example

Two states. In state 0, action 0 stays and earns 1; action 1 moves to state 1 and earns 0.
State 1 is a trap that earns 2 forever.

```python
>>> P = np.zeros((2, 2, 2)); P[0, 0, 0] = 1; P[0, 1, 1] = 1; P[1, :, 1] = 1
>>> R = np.array([[1.0, 0.0], [2.0, 2.0]])
>>> V, pi = value_iteration(P, R, 0.9)
>>> V.round(6), pi
(array([18., 20.]), array([1, 0]))
>>> policy_evaluation(P, R, np.array([0, 0]), 0.9).round(6)
array([10., 20.])
```

## Constraints

- NumPy only. Vectorize each sweep: `np.einsum` or `P @ V` gives every $Q(s, a)$ at once.
- `S` and `A` are small (up to ~50). Tests use `tol` well above float error.
