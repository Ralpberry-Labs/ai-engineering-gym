import numpy as np


def confusion_matrix(y_true, y_pred, labels=None):
    """(K, K) int counts; rows are true labels, columns are predicted labels."""
    raise NotImplementedError


def accuracy(y_true, y_pred):
    """Fraction of rows where y_true == y_pred, as a float."""
    raise NotImplementedError


def precision_recall_f1(y_true, y_pred, average="binary", pos_label=1):
    """(precision, recall, f1) for pos_label ("binary") or averaged over labels ("macro"). 0 on zero division."""
    raise NotImplementedError
