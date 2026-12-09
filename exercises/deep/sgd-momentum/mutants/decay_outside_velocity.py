import numpy as np


def sgd_init(params):
    """Optimizer state: {"v": {name: zeros_like(param)}}."""
    return {"v": {k: np.zeros_like(p) for k, p in params.items()}}


def sgd_step(params, grads, state, lr=0.01, momentum=0.9, nesterov=False, weight_decay=0.0):
    """One SGD step. Pure: returns (new_params, new_state) without modifying the inputs."""
    new_params, new_v = {}, {}
    for k, p in params.items():
        g = grads[k]
        v = momentum * state["v"][k] + g
        step = g + momentum * v if nesterov else v
        new_params[k] = p - lr * step - lr * weight_decay * p
        new_v[k] = v
    return new_params, {"v": new_v}
