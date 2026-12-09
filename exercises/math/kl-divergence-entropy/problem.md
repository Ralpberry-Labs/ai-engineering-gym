# Entropy, cross-entropy and KL divergence

Three quantities measure probability distributions, and they show up in almost every
training loss:

$$H(p) = -\sum_i p_i \log p_i \qquad H(p, q) = -\sum_i p_i \log q_i \qquad \mathrm{KL}(p \,\|\, q) = \sum_i p_i \log \frac{p_i}{q_i}$$

They are tied together by $H(p, q) = H(p) + \mathrm{KL}(p \,\|\, q)$.
Use natural logs (nats).

Real distributions have zeros: one-hot labels, masked tokens, a top-k sampler.
Two rules keep the numbers finite:

- **$0 \log 0 = 0$.** A term with $p_i = 0$ contributes nothing, whatever $q_i$ is. Do not compute `0 * log(0)`, which is `nan`.
- **Floor $q$.** Use $\log \max(q_i, \epsilon)$, so a model that gives probability 0 to a real outcome gets a large finite loss, not `inf`.

## Task

Write three functions. Each takes arrays of any shape (`p` and `q` have the same shape),
reduces along `axis`, and returns an array with that axis removed (a 0-d result for 1-D input):

- `entropy(p, axis=-1)`
- `cross_entropy(p, q, axis=-1, eps=1e-12)`
- `kl_divergence(p, q, axis=-1, eps=1e-12)`, which is $\mathrm{KL}(p \,\|\, q)$. Note the order: `p` is the "true" distribution.

Assume `p` and `q` are valid distributions along `axis` (nonnegative, sum to 1). Do not change the inputs.

## Example

```python
>>> p = np.array([0.5, 0.5, 0.0])
>>> q = np.array([0.25, 0.25, 0.5])
>>> entropy(p)                 # log 2
0.6931471805599453
>>> cross_entropy(p, q)        # log 4
1.3862943611198906
>>> kl_divergence(p, q)        # log 2
0.6931471805599453
>>> entropy(np.array([1.0, 0.0]))
0.0
```

## Constraints

- NumPy only. No `scipy.special.xlogy` or `scipy.stats.entropy`.
- No `nan` or `inf` in any output for valid inputs, including zeros in `p` or `q`.
