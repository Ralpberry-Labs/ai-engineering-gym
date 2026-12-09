## Why this matters

- **The Bellman equation is the spine of RL.** Every value-based method (DQN, critics in actor-critic, PPO's value head, the value model in RLHF) is trying to satisfy $V = R + \gamma P V$ from samples, because the real `P` is unknown. Here you saw it solved exactly.
- **Convergence is guaranteed** because the Bellman update is a $\gamma$-contraction: each sweep shrinks the error by at least a factor $\gamma$. That is also why $\gamma$ close to 1 converges slowly; the horizon is about $1/(1-\gamma)$ steps.
- Planning with a known model is still used in practice: inventory and queueing control, robot motion on small discretized maps, and as the inner loop of model-based RL.

## Going further

- Policy iteration: alternate exact policy evaluation (a linear solve) and greedy improvement. It usually converges in a handful of iterations.
- Replace `P` with samples and you get TD learning and Q-learning: the next exercise.
