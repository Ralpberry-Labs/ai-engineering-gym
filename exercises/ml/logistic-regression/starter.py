import numpy as np


def sigmoid(z):
    """Elementwise 1 / (1 + exp(-z)) that never overflows."""
    raise NotImplementedError


def loss_and_grad(X, y, w, b, l2=0.0):
    """Mean BCE from logits + (l2/2)*||w||^2. Return (loss, dw, db). The bias is not penalised."""
    raise NotImplementedError


def fit(X, y, lr=0.1, epochs=200, l2=0.0):
    """Full-batch gradient descent from zeros. Return (w, b)."""
    raise NotImplementedError


def predict_proba(X, w, b):
    """Probability of class 1 for each row, shape (n,)."""
    raise NotImplementedError


def predict(X, w, b, threshold=0.5):
    """Integer labels: 1 where predict_proba >= threshold, else 0."""
    raise NotImplementedError
