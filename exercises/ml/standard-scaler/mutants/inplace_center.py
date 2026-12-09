import numpy as np


class StandardScaler:
    """Per-column standardization with statistics frozen at fit time."""

    def fit(self, X):
        """Learn mean_ and scale_ (population std, 0 -> 1) from X of shape (n, d). Return self."""
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        X -= self.mean_
        std = X.std(axis=0)  # ddof=0: population std
        # A constant column would divide by zero; scale 1 maps it to all zeros.
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X):
        """Return (X - mean_) / scale_ as a new float array."""
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.scale_

    def inverse_transform(self, Z):
        """Return Z * scale_ + mean_."""
        Z = np.asarray(Z, dtype=float)
        return Z * self.scale_ + self.mean_

    def fit_transform(self, X):
        """fit(X), then transform(X)."""
        return self.fit(X).transform(X)
