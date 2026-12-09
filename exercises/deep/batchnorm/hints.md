`x.mean(axis=0)` and `x.var(axis=0)` give per-feature stats over the batch; `np.var` divides by `N` by default, which is the biased variance you want.
---
Handle `train=False` first: normalize with `running_mean` and `running_var`, return copies of them unchanged, and `None` for the cache. Never touch the batch stats there.
---
Cache `x_hat`, `1/sqrt(var + eps)` and `gamma`. Then `dbeta = dout.sum(0)`, `dgamma = (dout * x_hat).sum(0)`.
---
For `dx`, set `dxh = dout * gamma` and apply `inv_std / N * (N * dxh - dxh.sum(0) - x_hat * (dxh * x_hat).sum(0))`. The two sums are the gradient paths through the mean and the variance.
