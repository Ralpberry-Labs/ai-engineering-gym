import numpy as np


def mse_loss_and_grad(X, y, w, b):
    """Return (loss, dw, db) for MSE of predictions X @ w + b against y."""
    raise NotImplementedError


def fit_linear_gd(X, y, lr=0.1, epochs=100):
    """Full-batch gradient descent from zeros. Return (w, b, losses); losses[t] is the loss before step t."""
    raise NotImplementedError


def closed_form(X, y):
    """Exact least-squares (w, b) via np.linalg.lstsq with a column of ones."""
    raise NotImplementedError
