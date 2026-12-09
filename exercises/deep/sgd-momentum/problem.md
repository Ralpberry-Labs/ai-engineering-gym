# SGD with momentum and Nesterov

Plain gradient descent moves each parameter against its gradient: $p \leftarrow p - \eta g$. On real loss surfaces, long narrow valleys make it zig-zag. **Momentum** keeps a running velocity so steps that agree build up speed and steps that disagree cancel out. It is still the standard optimizer for training CNNs on images.

This is the PyTorch `torch.optim.SGD` update. For each parameter $p$ with gradient $g$, learning rate $\eta$, momentum $\mu$ and weight decay $\lambda$:

$$g \leftarrow g + \lambda p \qquad \text{(L2 weight decay, added to the gradient)}$$
$$v \leftarrow \mu v + g$$
$$p \leftarrow p - \eta \cdot \begin{cases} g + \mu v & \text{Nesterov} \\ v & \text{otherwise} \end{cases}$$

With $\mu = 0$ it is plain SGD. The velocity $v$ starts at zero.

## Task

Write two **pure** functions in `solution.py`. `params` and `grads` are dicts mapping a name (like `"W1"`) to a `float64` array; `grads[k]` has the shape of `params[k]`.

- `sgd_init(params)` returns the optimizer state: `{"v": {name: zeros like the param}}`.
- `sgd_step(params, grads, state, lr=0.01, momentum=0.9, nesterov=False, weight_decay=0.0)` returns `(new_params, new_state)`.

Pure means: build and return **new** dicts and arrays. Do not modify `params`, `grads` or `state` (no `-=` on their arrays). The caller decides what to keep.

## Example

```python
>>> p = {"w": np.array([1.0, -2.0])}
>>> g = {"w": np.array([0.5, 0.5])}
>>> s = sgd_init(p)
>>> p, s = sgd_step(p, g, s, lr=0.1, momentum=0.9)
>>> p["w"], s["v"]["w"]
(array([ 0.95, -2.05]), array([0.5, 0.5]))
>>> p, s = sgd_step(p, g, s, lr=0.1, momentum=0.9)   # velocity 0.9*0.5 + 0.5 = 0.95
>>> p["w"]
array([ 0.855, -2.145])
```

## Constraints

- NumPy only. Loop over the dict keys; do not assume any particular names.
- Return new arrays even when `momentum=0`.
