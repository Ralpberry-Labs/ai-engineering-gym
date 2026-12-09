import numpy as np


def mse_loss_and_grad(X, y, w, b):
    """Return (loss, dw, db) for MSE of predictions X @ w + b against y."""
    n = X.shape[0]
    r = X @ w + b - y
    loss = float(np.mean(r ** 2))
    dw = (2.0 / n) * (X.T @ r)
    db = float((2.0 / n) * np.sum(r))
    return loss, dw, db


def fit_linear_gd(X, y, lr=0.1, epochs=100):
    """Full-batch gradient descent from zeros. Return (w, b, losses); losses[t] is the loss before step t."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    b = 0.0
    losses = []
    for _ in range(epochs):
        loss, dw, db = mse_loss_and_grad(X, y, w, b)
        w = w - lr * dw
        b = b - lr * db
        losses.append(mse_loss_and_grad(X, y, w, b)[0])
    return w, b, losses


def closed_form(X, y):
    """Exact least-squares (w, b) via np.linalg.lstsq with a column of ones."""
    X = np.asarray(X, dtype=float)
    A = np.hstack([X, np.ones((X.shape[0], 1))])
    theta = np.linalg.lstsq(A, y, rcond=None)[0]
    return theta[:-1], float(theta[-1])
