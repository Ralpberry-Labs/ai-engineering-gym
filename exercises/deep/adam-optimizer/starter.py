import numpy as np


def adam_init(params):
    """{"t": 0, "m": {name: zeros_like}, "v": {name: zeros_like}}."""
    raise NotImplementedError


def adam_step(params, grads, state, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
    """One AdamW step. Pure: returns (new_params, new_state) without modifying the inputs."""
    raise NotImplementedError
