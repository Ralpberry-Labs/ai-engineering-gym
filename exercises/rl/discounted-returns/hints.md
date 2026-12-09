Walk backwards. Keep one running value, start it at `last_value` (or 0), and at each step set `running = r[t] + gamma * running`.
---
A done at step `t` must cut the link to the future. Multiply the running value by `(1 - dones[t])` (or `~dones[t]`) before adding it. Use the flag of step `t`, not of `t + 1`.
---
For the batched case `running` has shape `(N,)`. `np.broadcast_to(last_value, rewards.shape[1:])` turns a scalar or `None -> 0.0` into the right shape. Allocate the output with `np.array(rewards, dtype=float)`-style copying so you never write into the caller's array.
