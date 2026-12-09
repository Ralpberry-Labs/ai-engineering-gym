import numpy as np


class MultinomialNB:
    """Multinomial naive Bayes with Laplace smoothing, computed in log space."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        """Learn classes_, class_log_prior_ (C,) and feature_log_prob_ (C, V). Return self."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        C, V = len(self.classes_), X.shape[1]
        onehot = np.zeros((len(y), C))
        onehot[np.arange(len(y)), y_idx] = 1.0
        self.class_log_prior_ = np.log(onehot.sum(axis=0) / len(y))
        word_counts = onehot.T @ X                          # (C, V): N_cj
        smoothed = word_counts + self.alpha
        self.feature_log_prob_ = np.log(smoothed) - np.log(word_counts.sum(axis=1, keepdims=True) + self.alpha)
        return self

    def joint_log_likelihood(self, X):
        """(m, C): log P(c) + sum_j x_j log theta_cj."""
        X = np.asarray(X, dtype=float)
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    def predict_log_proba(self, X):
        """(m, C) log posteriors, normalized with log-sum-exp."""
        jll = self.joint_log_likelihood(X)
        mx = jll.max(axis=1, keepdims=True)
        return jll - (mx + np.log(np.exp(jll - mx).sum(axis=1, keepdims=True)))

    def predict(self, X):
        """(m,) labels from classes_."""
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]
