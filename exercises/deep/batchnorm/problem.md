# Batch normalization

Batch normalization standardizes each feature over the batch, then lets the network rescale it with learned parameters. It made deep CNNs much easier to train, and it is still in most vision models.

For `x` of shape `(N, D)` and feature $j$, in **train mode**:

$$\mu_j = \frac1N \sum_n x_{nj}, \qquad \sigma^2_j = \frac1N \sum_n (x_{nj} - \mu_j)^2 \quad \text{(biased: divide by } N\text{)}$$
$$\hat x_{nj} = \frac{x_{nj} - \mu_j}{\sqrt{\sigma^2_j + \epsilon}}, \qquad \text{out}_{nj} = \gamma_j \hat x_{nj} + \beta_j$$

Train mode also updates exponential running averages that are used later at inference:

$$\text{running\_mean} \leftarrow (1 - m)\,\text{running\_mean} + m\,\mu, \qquad \text{running\_var} \leftarrow (1 - m)\,\text{running\_var} + m\,\sigma^2$$

where $m$ is `momentum` (0.1 by default, the PyTorch convention: the weight of the **new** batch).

In **eval mode** there may be a single example, so batch statistics are meaningless. Eval mode uses `running_mean` and `running_var` in place of $\mu$ and $\sigma^2$, and does not update them.

## Task

Write two functions in `solution.py`.

- `batchnorm_forward(x, gamma, beta, running_mean, running_var, train=True, momentum=0.1, eps=1e-5)` returns `(out, cache, new_running_mean, new_running_var)`.
  - `x`: `(N, D)`. `gamma`, `beta`, `running_mean`, `running_var`: `(D,)`.
  - Train mode: normalize with the batch stats, return the updated running stats, and a `cache` (anything you like) for the backward pass.
  - Eval mode: normalize with the running stats, return them unchanged, and `cache = None`.
  - Do not modify any input array, including the running stats. Return new ones.
- `batchnorm_backward(dout, cache)` returns `(dx, dgamma, dbeta)` for train mode, with the shapes of `x`, `gamma`, `beta`.

The backward is the hard part: $\mu$ and $\sigma^2$ depend on every $x_{nj}$ in the column, so each input's gradient has three paths. With $d\hat x = \text{dout} \cdot \gamma$, the result per column is

$$dx = \frac{1}{N\sqrt{\sigma^2 + \epsilon}} \left( N\, d\hat x - \sum_n d\hat x - \hat x \sum_n (d\hat x \cdot \hat x) \right)$$

Derive it yourself if you can; the checks compare against the numerical gradient.

## Example

```python
>>> x = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 60.0]])
>>> out, cache, rm, rv = batchnorm_forward(x, np.ones(2), np.zeros(2), np.zeros(2), np.ones(2))
>>> out.round(4)
array([[-1.2247, -0.9258],
       [ 0.    , -0.4629],
       [ 1.2247,  1.3887]])
>>> rm, rv.round(4)      # 0.9 * old + 0.1 * batch stats
(array([0.3, 3. ]), array([ 1.1667, 47.5667]))
```

## Constraints

- NumPy only, vectorized over `N` and `D`.
- Use the biased variance (divide by `N`) for both normalization and the running average.
