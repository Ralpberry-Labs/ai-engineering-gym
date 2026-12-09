import numpy as np


def _check_two_classes(y):
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or n_pos == len(y):
        raise ValueError("AUC needs both positive and negative rows")
    return n_pos, len(y) - n_pos


def roc_curve(y_true, scores):
    """Return (fpr, tpr, thresholds); thresholds = [inf] + distinct scores, decreasing."""
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    n_pos, n_neg = _check_two_classes(y)
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted != 1)
    # Keep only the last row of each run of equal scores: tied rows cross the
    # threshold together, giving one (diagonal) step instead of a staircase.
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    tpr = np.r_[0.0, tps[last] / n_pos]
    fpr = np.r_[0.0, fps[last] / n_neg]
    thresholds = np.r_[np.inf, s_sorted[last]]
    return fpr, tpr, thresholds


def auc_trapezoid(x, y):
    """Area under the piecewise-linear curve through (x[i], y[i]); x non-decreasing."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def roc_auc(y_true, scores):
    """AUC of the ROC curve, as a float."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return auc_trapezoid(fpr, tpr)


def _average_ranks(s):
    order = np.argsort(s, kind="stable")
    s_sorted = s[order]
    n = len(s)
    # Start index of each run of equal values, and the run lengths.
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    lengths = np.diff(np.r_[starts, n])
    # Positions start..start+len-1 have 1-based ranks start+1..start+len; average them.
    avg = starts + (lengths + 1) / 2.0
    ranks = np.empty(n)
    ranks[order] = np.repeat(avg, lengths)
    return ranks


def roc_auc_rank(y_true, scores):
    """AUC from average ranks (Mann-Whitney U / (P * N))."""
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    n_pos, n_neg = _check_two_classes(y)
    ranks = _average_ranks(s)
    r_pos = ranks[y == 1].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
