Shapes are the whole game. `dx` must be `(N, D)` and you have `dout` `(N, H)` and `W` `(D, H)`: the only product that gives `(N, D)` is `dout @ W.T`. Do the same reasoning for `dW`.
---
Think about one output: $y_{nh} = \sum_d x_{nd} W_{dh} + b_h$. So $\partial y_{nh} / \partial W_{dh} = x_{nd}$, and summing over every example $n$ gives `dW = x.T @ dout`.
---
`b` is shared by every row of the batch, so each row sends it a gradient and they add up: `db = dout.sum(axis=0)`. Use `sum`, not `mean`; the loss already decides whether to average.
