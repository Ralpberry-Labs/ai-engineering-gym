import numpy as np


def adam_init(params):
    """{"t": 0, "m": {name: zeros_like}, "v": {name: zeros_like}}."""
    return {
        "t": 0,
        "m": {k: np.zeros_like(p) for k, p in params.items()},
        "v": {k: np.zeros_like(p) for k, p in params.items()},
    }


def adam_step(params, grads, state, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
    """One AdamW step. Pure: returns (new_params, new_state) without modifying the inputs."""
    t = state["t"] + 1
    bc1 = 1.0 - beta1 ** t
    bc2 = 1.0 - beta2 ** t
    new_params, new_m, new_v = {}, {}, {}
    for k, p in params.items():
        g = grads[k]
        m = state["m"][k]
        v = state["v"][k]
        m *= beta1
        m += (1.0 - beta1) * g
        v *= beta2
        v += (1.0 - beta2) * g * g
        m_hat = m / bc1
        v_hat = v / bc2
        # Decoupled weight decay: shrink p directly, not through the gradient.
        new_params[k] = p - lr * (m_hat / (np.sqrt(v_hat) + eps) + weight_decay * p)
        new_m[k] = m
        new_v[k] = v
    return new_params, {"t": t, "m": new_m, "v": new_v}
