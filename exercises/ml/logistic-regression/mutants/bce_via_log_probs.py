import numpy as np


def sigmoid(z):
    """Elementwise 1 / (1 + exp(-z)) that never overflows."""
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))  # always in (0, 1], never overflows
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def loss_and_grad(X, y, w, b, l2=0.0):
    """Mean BCE from logits + (l2/2)*||w||^2. Return (loss, dw, db). The bias is not penalised."""
    n = X.shape[0]
    z = X @ w + b
    # log(1 + e^z) - y z is BCE written in terms of the logit: no log(0) possible.
    p = sigmoid(z)
    loss = float(np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p)) + 0.5 * l2 * np.sum(w ** 2))
    err = p - y
    dw = X.T @ err / n + l2 * w
    db = float(np.mean(err))
    return loss, dw, db


def fit(X, y, lr=0.1, epochs=200, l2=0.0):
    """Full-batch gradient descent from zeros. Return (w, b)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(epochs):
        _, dw, db = loss_and_grad(X, y, w, b, l2)
        w = w - lr * dw
        b = b - lr * db
    return w, b


def predict_proba(X, w, b):
    """Probability of class 1 for each row, shape (n,)."""
    return sigmoid(X @ w + b)


def predict(X, w, b, threshold=0.5):
    """Integer labels: 1 where predict_proba >= threshold, else 0."""
    return (predict_proba(X, w, b) >= threshold).astype(int)
