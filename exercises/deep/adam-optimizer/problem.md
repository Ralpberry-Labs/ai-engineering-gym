# Adam and AdamW

Adam is the default optimizer for transformers. It keeps two running averages per parameter: the mean of the gradients $m$ (like momentum) and the mean of the squared gradients $v$. Each parameter then gets its own step size, roughly $\eta$ in the direction of its recent gradient, whatever the gradient's raw scale.

At step $t$ (starting at 1), for each parameter $p$ with gradient $g$:

$$m \leftarrow \beta_1 m + (1-\beta_1)\, g \qquad v \leftarrow \beta_2 v + (1-\beta_2)\, g^2$$
$$\hat m = \frac{m}{1-\beta_1^t} \qquad \hat v = \frac{v}{1-\beta_2^t}$$
$$p \leftarrow p - \eta\left(\frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda\, p\right)$$

$m$ and $v$ start at zero, so without the **bias correction** ($\hat m$, $\hat v$) the first steps would be much too small.

The $\lambda p$ term is **decoupled weight decay** (AdamW). It shrinks the weights directly. It is *not* added to $g$: if it were, Adam would divide it by $\sqrt{\hat v}$ and large-gradient weights would barely decay.

## Task

Write two **pure** functions in `solution.py`. `params` and `grads` are dicts mapping names to `float64` arrays.

- `adam_init(params)` returns `{"t": 0, "m": {name: zeros}, "v": {name: zeros}}`.
- `adam_step(params, grads, state, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)` returns `(new_params, new_state)`.
  - Increment `t` **first**, then use the new `t` in the bias correction. After the first call `new_state["t"] == 1`.
  - Build new dicts and arrays. Do not modify `params`, `grads` or `state`.

## Example

```python
>>> p = {"w": np.array([1.0, -1.0, 0.5])}
>>> g = {"w": np.array([0.01, -20.0, 3.0])}
>>> p, s = adam_step(p, g, adam_init(p), lr=0.1)
>>> p["w"].round(6)   # the first step moves every weight by about lr, whatever |g| is
array([ 0.9, -0.9,  0.4])
>>> s["t"]
1
```

## Constraints

- NumPy only. Loop over the dict keys.
- `eps` goes outside the square root: `sqrt(v_hat) + eps`.
