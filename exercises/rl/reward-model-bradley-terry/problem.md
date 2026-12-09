# Reward model loss (Bradley-Terry)

RLHF starts with people comparing two answers to the same prompt and picking the better one.
A reward model maps each (prompt, answer) to a scalar score $r$. The **Bradley-Terry** model says
the chance that the chosen answer beats the rejected one is

$$P(\text{chosen} \succ \text{rejected}) = \sigma(r_c - r_r), \qquad \sigma(x) = \frac{1}{1 + e^{-x}},$$

so the training loss over a batch of $B$ pairs is the mean negative log-likelihood

$$\mathcal{L} = \frac1B \sum_i -\log \sigma(r_{c,i} - r_{r,i} - m_i).$$

The optional margin $m_i \ge 0$ (used in Llama 2) demands a bigger gap when annotators were very sure.

Written literally this overflows: for a gap of $-1000$, `np.exp(1000)` is `inf`.
Use $-\log\sigma(x) = \log(1 + e^{-x})$ = `np.logaddexp(0, -x)`, which is finite for every `x`.

## Task

Write `bradley_terry_loss(r_chosen, r_rejected, margin=0.0)` that returns
`(loss, d_chosen, d_rejected, accuracy)`.

- `r_chosen`, `r_rejected`: float arrays `(B,)`. `margin`: scalar or `(B,)`.
- `loss`: Python float, the mean above.
- `d_chosen`, `d_rejected`: float64 `(B,)`, gradients of `loss` with respect to each input.
  With $x_i = r_{c,i} - r_{r,i} - m_i$: $\partial \mathcal{L} / \partial r_{c,i} = -\sigma(-x_i)/B$ and $\partial \mathcal{L} / \partial r_{r,i} = +\sigma(-x_i)/B$.
- `accuracy`: Python float, the fraction of pairs with `r_chosen > r_rejected` (strictly; ties count as wrong; the margin is not used here).
- Everything must stay finite for score gaps of $\pm 1000$.

## Example

```python
>>> loss, dc, dr, acc = bradley_terry_loss(np.array([0.0, 2.0]), np.array([0.0, 0.0]))
>>> round(loss, 6), acc
(0.410038, 0.5)
>>> dc.round(6)
array([-0.25    , -0.059601])
```

Equal scores give $\log 2 \approx 0.693$; a gap of 2 gives $\log(1 + e^{-2}) \approx 0.127$.

## Constraints

- NumPy only (`np.logaddexp` is fine). Do not change the inputs.
