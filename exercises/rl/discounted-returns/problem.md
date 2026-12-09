# Discounted returns with episode boundaries

An RL agent collects a rollout: a reward $r_t$ for every step $t = 0 \dots T-1$.
The **discounted return** from step $t$ is everything it earns from there on,
with later rewards shrunk by $\gamma \in [0, 1]$:

$$G_t = r_t + \gamma\, r_{t+1} + \gamma^2 r_{t+2} + \dots$$

Computed backwards it is one line: $G_t = r_t + \gamma\, G_{t+1}$.

Real rollouts have two complications:

- **Episode boundaries.** A rollout buffer holds several episodes back to back.
  `dones[t] = True` means the episode ended right after step $t$. The return
  must not reach across that boundary: $G_t = r_t$ there.
- **Truncation.** The buffer usually stops mid-episode. The rewards after the
  last step are unknown, so we plug in a value estimate $V(s_T)$ =
  `last_value` for them. If the last step is a `done`, there is nothing to plug in.

So the rule is

$$G_t = r_t + \gamma\,(1 - d_t)\,G_{t+1}, \qquad G_T = \texttt{last\_value} \ (\text{or } 0).$$

## Task

Write `discounted_returns(rewards, dones, gamma, last_value=None)`.

- `rewards`: shape `(T,)` for one environment or `(T, N)` for `N` parallel environments.
  May be an int array.
- `dones`: bool array, same shape as `rewards`.
- `gamma`: float in `[0, 1]`.
- `last_value`: `None` (treat as 0), a scalar, or an array of shape `(N,)` for the batched case.

Return a float64 array of returns with the same shape as `rewards`.
If `T == 0`, return an empty float64 array of that shape. Do not change the inputs.

## Example

```python
>>> discounted_returns(np.array([1.0, 1.0, 1.0]), np.array([False, False, False]), 0.9)
array([2.71, 1.9 , 1.  ])
>>> discounted_returns(np.array([1.0, 2.0, 3.0, 4.0]),
...                    np.array([False, True, False, False]), 0.5, last_value=10.0)
array([2. , 2. , 7.5, 9. ])
```

In the second call the first episode ends after step 1, so steps 0 and 1 never see
the 3, 4 or 10. Steps 2 and 3 are truncated, so they bootstrap from `last_value`.

## Constraints

- NumPy only. A Python loop over time is fine; vectorize over the `N` environments.
- `T` can be 0.
