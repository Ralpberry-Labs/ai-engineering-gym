import numpy as np


def roc_curve(y_true, scores):
    """Return (fpr, tpr, thresholds); thresholds = [inf] + distinct scores, decreasing."""
    raise NotImplementedError


def auc_trapezoid(x, y):
    """Area under the piecewise-linear curve through (x[i], y[i]); x non-decreasing."""
    raise NotImplementedError


def roc_auc(y_true, scores):
    """AUC of the ROC curve, as a float."""
    raise NotImplementedError


def roc_auc_rank(y_true, scores):
    """AUC from average ranks (Mann-Whitney U / (P * N))."""
    raise NotImplementedError
