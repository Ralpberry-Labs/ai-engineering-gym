# Generalized advantage estimation (GAE)

Policy-gradient methods need an **advantage** $A_t$: how much better the action at step $t$
was than the critic expected. Two simple choices sit at opposite ends:

- the one-step TD error $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$: low variance, but biased by a wrong $V$;
- the full return minus the baseline $G_t - V(s_t)$: unbiased, but noisy.

GAE blends them with a knob $\lambda \in [0, 1]$:

$$A_t = \delta_t + \gamma\lambda\, A_{t+1}, \qquad A_T = 0.$$

With episode ends, a done after step $t$ cuts both the bootstrap and the recursion:

$$\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t), \qquad A_t = \delta_t + \gamma\lambda (1 - d_t) A_{t+1}.$$

$V(s_{t+1})$ is `values[t + 1]`, and for the last step it is `last_value`.

## Task

Write `gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95)` that returns
`(advantages, returns)`.

- `rewards`, `values`, `dones`: shape `(T,)` or `(T, N)` for `N` parallel environments.
  `dones[t] = True` means the episode ended right after step `t`.
- `last_value`: scalar, or shape `(N,)`: the critic's value of the state after the last step.
- `advantages`: float64, same shape as `rewards`.
- `returns = advantages + values`: the targets the value head is trained toward.

Do not change the inputs.

## Example

```python
>>> adv, ret = gae(np.array([1.0, 1.0]), np.array([0.5, 0.5]),
...                np.array([False, False]), last_value=0.5, gamma=1.0, lam=1.0)
>>> adv, ret
(array([2., 1.]), array([2.5, 1.5]))
>>> gae(np.array([1.0, 1.0]), np.array([0.5, 0.5]),
...     np.array([False, False]), last_value=0.5, gamma=1.0, lam=0.0)[0]
array([1., 1.])
```

With $\lambda = 1$ the advantage is the bootstrapped return minus the value.
With $\lambda = 0$ it is just the TD error.

## Constraints

- NumPy only. A Python loop over `T` is fine; vectorize over `N`.
