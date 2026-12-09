Go backwards in time with two things in hand: the value of the next state (`last_value` at first, then `values[t]` after each step) and the running advantage (0 at first).
---
At each step: `delta = r[t] + gamma * (1 - done[t]) * next_value - values[t]`, then `running = delta + gamma * lam * (1 - done[t]) * running`. The done mask goes in **both** places.
---
`returns = advantages + values`. For the batched case, `np.broadcast_to(last_value, rewards.shape[1:])` gives the next-value vector the right shape.
