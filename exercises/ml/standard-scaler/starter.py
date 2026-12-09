import numpy as np


class StandardScaler:
    """Per-column standardization with statistics frozen at fit time."""

    def fit(self, X):
        """Learn mean_ and scale_ (population std, 0 -> 1) from X of shape (n, d). Return self."""
        raise NotImplementedError

    def transform(self, X):
        """Return (X - mean_) / scale_ as a new float array."""
        raise NotImplementedError

    def inverse_transform(self, Z):
        """Return Z * scale_ + mean_."""
        raise NotImplementedError

    def fit_transform(self, X):
        """fit(X), then transform(X)."""
        raise NotImplementedError
