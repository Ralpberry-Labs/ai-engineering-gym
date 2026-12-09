import numpy as np


class MultinomialNB:
    """Multinomial naive Bayes with Laplace smoothing, computed in log space."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        """Learn classes_, class_log_prior_ (C,) and feature_log_prob_ (C, V). Return self."""
        raise NotImplementedError

    def joint_log_likelihood(self, X):
        """(m, C): log P(c) + sum_j x_j log theta_cj."""
        raise NotImplementedError

    def predict_log_proba(self, X):
        """(m, C) log posteriors, normalized with log-sum-exp."""
        raise NotImplementedError

    def predict(self, X):
        """(m,) labels from classes_."""
        raise NotImplementedError
