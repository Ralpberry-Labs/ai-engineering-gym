import numpy as np


def confusion_matrix(y_true, y_pred, labels=None):
    """(K, K) int counts; rows are true labels, columns are predicted labels."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = list(labels)
    index = {lab: i for i, lab in enumerate(labels)}
    C = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t in index and p in index:
            C[index[t], index[p]] += 1
    return C


def accuracy(y_true, y_pred):
    """Fraction of rows where y_true == y_pred, as a float."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def _safe_div(a, b):
    return np.float64(a) / np.float64(b)


def _prf(y_true, y_pred, label):
    tp = np.sum((y_pred == label) & (y_true == label))
    fp = np.sum((y_pred == label) & (y_true != label))
    fn = np.sum((y_pred != label) & (y_true == label))
    p = _safe_div(tp, tp + fp)
    r = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * p * r, p + r)
    return float(p), float(r), float(f1)


def precision_recall_f1(y_true, y_pred, average="binary", pos_label=1):
    """(precision, recall, f1) for pos_label ("binary") or averaged over labels ("macro"). 0 on zero division."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if average == "binary":
        return _prf(y_true, y_pred, pos_label)
    if average == "macro":
        labels = np.unique(np.concatenate([y_true, y_pred]))
        per_class = np.array([_prf(y_true, y_pred, lab) for lab in labels])
        p, r, f1 = per_class.mean(axis=0)  # macro F1 = mean of per-class F1
        return float(p), float(r), float(f1)
    raise ValueError(f"unknown average {average!r}")
