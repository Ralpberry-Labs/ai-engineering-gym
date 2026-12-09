import numpy as np


def minimize(grad, x0, lr, steps, method="gd", beta=0.9):
    """Run `steps` updates from x0. Returns the trajectory, shape (steps + 1, d).

    method: "gd", "momentum" or "nesterov". Row 0 is x0. Does not modify x0.
    """
    if method not in ("gd", "momentum", "nesterov"):
        raise ValueError(f"unknown method {method!r}")
    x = np.array(x0, dtype=float)  # own float copy
    v = np.zeros_like(x)
    traj = [x.copy()]
    for _ in range(steps):
        if method == "gd":
            x = x - lr * grad(x)
        elif method == "momentum":
            v = beta * v + (1 - beta) * grad(x)
            x = x - lr * v
        else:  # nesterov: gradient at the look-ahead point
            v = beta * v + grad(x - lr * beta * v)
            x = x - lr * v
        traj.append(x.copy())
    return np.stack(traj)
