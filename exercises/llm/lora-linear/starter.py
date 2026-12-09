import numpy as np


class LoRALinear:
    """A frozen linear layer y = x @ weight plus a low-rank adapter.

    weight: (d_in, d_out), copied so the caller's array is never changed.
    A: (d_in, r), random. B: (r, d_out), zeros. scale = alpha / r.
    """

    def __init__(self, weight, r, alpha, seed=0):
        raise NotImplementedError

    def delta(self):
        """The weight update the adapter represents: (A @ B) * scale, shape (d_in, d_out)."""
        raise NotImplementedError

    def forward(self, x):
        """x: (..., d_in) -> (..., d_out)."""
        raise NotImplementedError

    def merge(self):
        """Fold the adapter into weight for zero-overhead inference. Calling it twice is a no-op."""
        raise NotImplementedError

    def unmerge(self):
        """Undo merge(), restoring the base weight. A no-op if not merged."""
        raise NotImplementedError

    def num_trainable(self):
        """Number of trainable parameters: the entries of A and B."""
        raise NotImplementedError
