Loop over `params.items()` and fill two new dicts, one for the new parameters and one for the new velocities. Return `new_params, {"v": new_v}`.
---
Order matters: first add weight decay to the gradient, then update the velocity, then pick the step (`v`, or `g + momentum * v` for Nesterov).
---
`p - lr * step` creates a new array. `p -= lr * step` overwrites the caller's array, which breaks anything that kept a reference to it (an EMA copy, a checkpoint, a test).
