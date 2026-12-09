import numpy as np


def minimize(grad, x0, lr, steps, method="gd", beta=0.9):
    """Run `steps` updates from x0. Returns the trajectory, shape (steps + 1, d).

    method: "gd", "momentum" or "nesterov". Row 0 is x0. Does not modify x0.
    """
    raise NotImplementedError
