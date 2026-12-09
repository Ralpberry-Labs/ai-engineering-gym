# LoRA adapter: forward, merge, unmerge

Fine-tuning every weight of a 7B model means storing and updating 7 billion numbers. **LoRA** (Low-Rank Adaptation) freezes the base weight $W$ and learns a small update with rank $r$:

$$y = xW + \frac{\alpha}{r}\,(xA)B, \qquad A \in \mathbb{R}^{d_{in} \times r},\; B \in \mathbb{R}^{r \times d_{out}}$$

With $d_{in} = d_{out} = 4096$ and $r = 8$, the adapter has 65k parameters instead of 16.8M.

Two details matter in practice:

- **$B$ starts at zero**, so on step 0 the model is exactly the base model. $A$ is random, so gradients can flow into $B$.
- **Merging.** For serving, fold the update into the weight, $W' = W + \frac{\alpha}{r} AB$, and the adapter costs nothing at inference. Unmerging restores $W$ so you can swap in another adapter.

## Task

Write the class `LoRALinear` in `solution.py`:

- `__init__(self, weight, r, alpha, seed=0)`: `weight` is `(d_in, d_out)`. Store a float64 **copy** in `self.weight`. Set `self.A` to a `(d_in, r)` random normal array scaled by $1/\sqrt{d_{in}}$ (use `np.random.default_rng(seed)`), `self.B` to zeros `(r, d_out)`, `self.scale = alpha / r` and `self.merged = False`.
- `delta()`: return `(A @ B) * scale`, shape `(d_in, d_out)`.
- `forward(x)`: `x` is `(..., d_in)`. Return `(..., d_out)`: the base output plus the adapter path, or only `x @ self.weight` when merged.
- `merge()`: add `delta()` to `self.weight` and set `merged = True`. Calling it again does nothing.
- `unmerge()`: subtract `delta()` and set `merged = False`. Does nothing if not merged.
- `num_trainable()`: number of entries in `A` and `B`.

The checks may assign new arrays to `layer.A` and `layer.B` to simulate training.

## Example

```python
>>> layer = LoRALinear(np.eye(2), r=1, alpha=4.0)
>>> layer.A = np.array([[1.0], [2.0]]); layer.B = np.array([[0.5, -1.0]])
>>> layer.forward(np.array([[1.0, 1.0]]))     # [1, 1] + 3 * [0.5, -1] * 4
array([[  7., -11.]])
>>> layer.merge(); layer.forward(np.array([[1.0, 1.0]]))
array([[  7., -11.]])
```

## Constraints

- NumPy only. Never modify the array passed as `weight`.
- `forward` must compute `(x @ A) @ B`, not `x @ (A @ B)`: the low-rank path is the whole point.
