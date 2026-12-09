import numpy as np
from aigym.harness import check, close, raises, unchanged


def _pairwise_auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def test_curve_tiny(m):
    """ROC points and thresholds on the worked example"""
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.4, 0.35, 0.8])
    fpr, tpr, thr = m.roc_curve(y, s)
    close(fpr, np.array([0.0, 0.0, 0.5, 0.5, 1.0]), what="fpr")
    close(tpr, np.array([0.0, 0.5, 0.5, 1.0, 1.0]), what="tpr")
    check(len(thr) == 5 and np.isinf(thr[0]) and thr[0] > 0, f"thresholds must start with +inf; got {thr}")
    close(np.asarray(thr)[1:], np.array([0.8, 0.4, 0.35, 0.1]), what="thresholds after +inf (decreasing)")


def test_auc_tiny(m):
    """AUC is 0.75 on the worked example, by both methods"""
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.4, 0.35, 0.8])
    close(m.roc_auc(y, s), 0.75, what="roc_auc")
    close(m.roc_auc_rank(y, s), 0.75, what="roc_auc_rank")
    close(m.auc_trapezoid([0, 0.5, 1], [0, 1, 1]), 0.75, what="auc_trapezoid([0,.5,1], [0,1,1])")


def test_curve_shape(m):
    """curve runs from (0, 0) to (1, 1), never goes down, thresholds decrease"""
    rng = np.random.default_rng(0)
    y = (rng.random(60) < 0.3).astype(int); y[:2] = [0, 1]
    s = np.round(rng.random(60), 1)
    fpr, tpr, thr = m.roc_curve(y, s)
    check(len(fpr) == len(tpr) == len(thr), "fpr, tpr and thresholds must have the same length")
    check(len(thr) == len(np.unique(s)) + 1, f"expected one point per distinct score plus the start; got {len(thr)} points")
    check(fpr[0] == 0 and tpr[0] == 0, f"curve must start at (0, 0); starts at ({fpr[0]}, {tpr[0]})")
    close(np.array([fpr[-1], tpr[-1]]), np.ones(2), what="last curve point")
    check(np.all(np.diff(fpr) >= 0) and np.all(np.diff(tpr) >= 0), "fpr and tpr must be non-decreasing")
    check(np.all(np.diff(thr) < 0), "thresholds must be strictly decreasing")


def test_ties_count_half(m):
    """a tied positive/negative pair counts half"""
    y = np.array([1, 0, 1, 0]); s = np.array([0.5, 0.5, 0.9, 0.1])
    close(m.roc_auc(y, s), 0.875, what="roc_auc with one tied pair")
    close(m.roc_auc(y[::-1].copy(), s[::-1].copy()), 0.875, what="roc_auc with the rows reversed (must not depend on order)")
    close(m.roc_auc_rank(y, s), 0.875, what="roc_auc_rank with one tied pair")


def test_all_tied(m):
    """all scores equal: one diagonal step and AUC 0.5"""
    y = np.array([1, 1, 0, 0, 0]); s = np.full(5, 0.3)
    fpr, tpr, _ = m.roc_curve(y, s)
    close(fpr, np.array([0.0, 1.0]), what="fpr for all-equal scores")
    close(tpr, np.array([0.0, 1.0]), what="tpr for all-equal scores")
    close(m.roc_auc(y, s), 0.5, what="roc_auc")
    close(m.roc_auc_rank(y, s), 0.5, what="roc_auc_rank")


def test_random_with_ties(m):
    """both AUCs match brute-force pair counting on data with many ties"""
    rng = np.random.default_rng(1)
    for trial in range(5):
        n = 80
        y = (rng.random(n) < 0.4).astype(int); y[:2] = [0, 1]
        s = np.round(rng.normal(size=n) + y * 0.8, 1)
        want = _pairwise_auc(y, s)
        close(m.roc_auc(y, s), want, what=f"roc_auc (trial {trial})")
        close(m.roc_auc_rank(y, s), want, what=f"roc_auc_rank (trial {trial})")


def test_perfect_and_inverted(m):
    """a perfect ranker scores 1 and a reversed one scores 0"""
    y = np.array([0, 0, 0, 1, 1]); s = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    close(m.roc_auc(y, s), 1.0, what="roc_auc of a perfect ranker")
    close(m.roc_auc(y, -s), 0.0, what="roc_auc of a reversed ranker")


def test_single_class_and_inputs(m):
    """one class only raises ValueError; inputs are not modified"""
    raises(ValueError, m.roc_auc, np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3]))
    raises(ValueError, m.roc_auc_rank, np.array([0, 0]), np.array([0.1, 0.2]))
    y = np.array([0, 1, 0, 1]); s = np.array([0.3, 0.2, 0.2, 0.9])
    unchanged(m.roc_curve, y, s)
    unchanged(m.roc_auc_rank, y, s)
