# Gradient clipping and warmup + cosine schedule

Two small functions keep large training runs from blowing up.

**Gradient clipping by global norm.** One bad batch can produce a huge gradient and undo hours of training. Clipping rescales the gradient when it is too long. Treat all gradients as one long vector:

$$\text{total} = \sqrt{\sum_k \lVert g_k \rVert^2}$$

If $\text{total} > \text{max\_norm}$, multiply **every** gradient by the same factor $\text{max\_norm} / (\text{total} + \epsilon)$. Using one shared factor keeps the direction of the update; only its length changes. If the total is already within `max_norm`, leave the gradients as they are (never scale them up).

**Learning-rate schedule.** A large learning rate at step 0 is unstable, because Adam's statistics are not warmed up and the weights are random. So the rate ramps up linearly, then decays along a half cosine:

- **Warmup**, `step < warmup_steps`: $\text{lr} = \text{max\_lr} \cdot \frac{\text{step} + 1}{\text{warmup\_steps}}$. Step 0 already gets a small nonzero rate; step `warmup_steps - 1` gets `max_lr`.
- **Decay**, `warmup_steps <= step < total_steps`: with $\text{progress} = \frac{\text{step} - \text{warmup\_steps}}{\text{total\_steps} - \text{warmup\_steps}} \in [0, 1)$,
$$\text{lr} = \text{min\_lr} + \tfrac12 (\text{max\_lr} - \text{min\_lr}) \left(1 + \cos(\pi \cdot \text{progress})\right)$$
- **After the end**, `step >= total_steps`: `min_lr`.

## Task

Write two functions in `solution.py`.

- `clip_grad_norm(grads, max_norm, eps=1e-6)` takes a dict `name -> float64 array` and returns `(clipped, total_norm)`: a **new** dict with the (possibly) rescaled gradients, and the global norm as a `float` measured **before** clipping. Do not modify `grads`.
- `lr_schedule(step, max_lr, warmup_steps, total_steps, min_lr=0.0)` returns the learning rate for an integer `step >= 0` as a `float`. `warmup_steps` may be 0 (no warmup). You can assume `total_steps > warmup_steps`.

## Example

```python
>>> g = {"W": np.array([[3.0, 0.0]]), "b": np.array([0.0, 4.0])}
>>> clipped, norm = clip_grad_norm(g, max_norm=1.0)
>>> norm
5.0
>>> clipped["W"].round(6), clipped["b"].round(6)
(array([[0.6, 0. ]]), array([0. , 0.8]))
>>> [round(lr_schedule(s, 1e-3, 10, 110), 6) for s in (0, 9, 10, 60, 110)]
[0.0001, 0.001, 0.001, 0.0005, 0.0]
```

## Constraints

- NumPy and `math` only.
- All-zero gradients must not produce `nan`.
