import numpy as np


def sgd_init(params):
    """Optimizer state: {"v": {name: zeros_like(param)}}."""
    raise NotImplementedError


def sgd_step(params, grads, state, lr=0.01, momentum=0.9, nesterov=False, weight_decay=0.0):
    """One SGD step. Pure: returns (new_params, new_state) without modifying the inputs."""
    raise NotImplementedError
