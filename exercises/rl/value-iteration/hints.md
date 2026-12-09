Compute all action values in one shot: `Q = R + gamma * np.einsum("ijk,k->ij", P, V)`. The sum runs over the *next* state, the last axis of `P`.
---
Policy evaluation picks one action per state: `Q[np.arange(S), policy]`. Value iteration takes `Q.max(axis=1)`. Everything else is the same loop.
---
Track `delta = np.max(np.abs(V_new - V))` and stop once it is below `tol`. Build the greedy policy from one more `Q` computed with the final `V`; `np.argmax(Q, axis=1)` breaks ties by the lowest index.
