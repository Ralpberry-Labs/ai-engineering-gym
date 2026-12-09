import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _ref_prf(t, p, lab):
    tp = np.sum((p == lab) & (t == lab)); fp = np.sum((p == lab) & (t != lab)); fn = np.sum((p != lab) & (t == lab))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return pr, rc, f1


def test_confusion_matrix_tiny(m):
    """rows are true labels, columns are predictions"""
    C = m.confusion_matrix([1, 1, 1, 0, 0], [1, 0, 0, 1, 0])
    same_shape(C, (2, 2), what="confusion matrix")
    check(np.asarray(C).tolist() == [[1, 1], [2, 1]],
          f"got {np.asarray(C).tolist()}, want [[1, 1], [2, 1]] (C[i, j] = true i, predicted j)")


def test_confusion_matrix_labels(m):
    """string labels, explicit label order, and a class that is never predicted"""
    t = ["cat", "dog", "bird", "dog", "bird"]
    p = ["cat", "cat", "cat", "dog", "cat"]
    C = m.confusion_matrix(t, p, labels=["dog", "cat", "bird"])
    want = [[1, 1, 0], [0, 1, 0], [0, 2, 0]]
    check(np.asarray(C).tolist() == want, f"got {np.asarray(C).tolist()}, want {want}")
    C2 = m.confusion_matrix(t, p)
    want2 = [[0, 2, 0], [0, 1, 0], [0, 1, 1]]  # sorted: bird, cat, dog
    check(np.asarray(C2).tolist() == want2, f"labels=None: got {np.asarray(C2).tolist()}, want {want2} (sorted labels)")


def test_binary_tiny(m):
    """binary precision, recall and F1 on the worked example"""
    p, r, f1 = m.precision_recall_f1([1, 1, 1, 0, 0], [1, 0, 0, 1, 0])
    close(p, 0.5, what="precision (TP / predicted positives)")
    close(r, 1 / 3, what="recall (TP / actual positives)")
    close(f1, 0.4, what="F1")


def test_accuracy(m):
    """accuracy is the fraction of matching rows"""
    close(m.accuracy([1, 1, 1, 0, 0], [1, 0, 0, 1, 0]), 0.4, what="accuracy")
    close(m.accuracy(np.array(["a", "b"]), np.array(["a", "b"])), 1.0, what="accuracy of a perfect match")


def test_zero_division(m):
    """a class never predicted or never present scores 0, not nan"""
    got = m.precision_recall_f1([0, 0, 1], [0, 0, 0])
    check(all(np.isfinite(g) for g in got), f"got {got}; return 0 instead of nan when a denominator is 0")
    close(np.array(got), np.zeros(3), what="metrics when class 1 is never predicted")
    got = m.precision_recall_f1([0, 0, 0], [0, 1, 0])
    close(np.array(got), np.zeros(3), what="metrics when class 1 is never present")


def test_pos_label(m):
    """pos_label picks which class counts as positive"""
    t = ["spam", "ham", "spam", "ham", "ham"]
    p = ["spam", "spam", "ham", "ham", "ham"]
    close(np.array(m.precision_recall_f1(t, p, pos_label="spam")), np.array([0.5, 0.5, 0.5]), what="spam metrics")
    close(np.array(m.precision_recall_f1(t, p, pos_label="ham")), np.array([2 / 3, 2 / 3, 2 / 3]), what="ham metrics")


def test_macro_random(m):
    """macro averages match a reference on 4 random classes"""
    rng = np.random.default_rng(0)
    t = rng.integers(0, 4, size=200)
    p = np.where(rng.random(200) < 0.6, t, rng.integers(0, 4, size=200))
    want = np.mean([_ref_prf(t, p, c) for c in range(4)], axis=0)
    close(np.array(m.precision_recall_f1(t, p, average="macro")), want, what="(macro P, macro R, macro F1)")


def test_macro_f1_is_mean_of_f1(m):
    """macro F1 is the mean of per-class F1, not F1 of the macro averages"""
    t = np.array([0, 0, 0, 0, 1, 1, 2])
    p = np.array([0, 0, 0, 0, 0, 1, 0])
    f1s = [_ref_prf(t, p, c)[2] for c in range(3)]
    got = m.precision_recall_f1(t, p, average="macro")
    close(got[2], np.mean(f1s), what="macro F1 (average the per-class F1 scores)")


def test_inputs_untouched(m):
    """does not modify the inputs"""
    t = np.array([0, 1, 2, 1]); p = np.array([0, 2, 2, 1])
    unchanged(m.confusion_matrix, t, p)
    unchanged(lambda a, b: m.precision_recall_f1(a, b, average="macro"), t, p)
