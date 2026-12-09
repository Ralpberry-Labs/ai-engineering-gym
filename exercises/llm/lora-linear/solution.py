import numpy as np


class LoRALinear:
    """A frozen linear layer y = x @ weight plus a low-rank adapter.

    weight: (d_in, d_out), copied so the caller's array is never changed.
    A: (d_in, r), random. B: (r, d_out), zeros. scale = alpha / r.
    """

    def __init__(self, weight, r, alpha, seed=0):
        self.weight = np.array(weight, dtype=np.float64)          # our own copy
        d_in, d_out = self.weight.shape
        rng = np.random.default_rng(seed)
        self.A = rng.normal(size=(d_in, r)) / np.sqrt(d_in)
        self.B = np.zeros((r, d_out))      # so the adapter starts as an exact no-op
        self.scale = alpha / r
        self.merged = False

    def delta(self):
        """The weight update the adapter represents: (A @ B) * scale, shape (d_in, d_out)."""
        return (self.A @ self.B) * self.scale

    def forward(self, x):
        """x: (..., d_in) -> (..., d_out)."""
        y = x @ self.weight
        if not self.merged:
            y = y + (x @ self.A) @ self.B * self.scale
        return y

    def merge(self):
        """Fold the adapter into weight for zero-overhead inference. Calling it twice is a no-op."""
        if not self.merged:
            self.weight = self.weight + self.delta()
            self.merged = True

    def unmerge(self):
        """Undo merge(), restoring the base weight. A no-op if not merged."""
        if self.merged:
            self.weight = self.weight - self.delta()
            self.merged = False

    def num_trainable(self):
        """Number of trainable parameters: the entries of A and B."""
        return self.A.size + self.B.size
