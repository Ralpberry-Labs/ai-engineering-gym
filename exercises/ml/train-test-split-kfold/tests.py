import numpy as np
from aigym.harness import check, raises, unchanged


def _cover(parts, n, what):
    allidx = np.concatenate(parts)
    check(len(allidx) == len(np.unique(allidx)), f"{what}: some index appears twice")
    check(np.array_equal(np.sort(allidx), np.arange(n)), f"{what}: indices must cover 0..{n - 1} exactly once")


def test_split_sizes(m):
    """test set has ceil(test_size * n) rows and train has the rest"""
    for n, ts, want in [(10, 0.25, 3), (100, 0.2, 20), (7, 0.5, 4)]:
        tr, te = m.train_test_split(n, test_size=ts, seed=1)
        check(len(te) == want, f"n={n}, test_size={ts}: test has {len(te)} rows, want ceil({ts}*{n}) = {want}")
        check(len(tr) == n - want, f"n={n}, test_size={ts}: train has {len(tr)} rows, want {n - want}")


def test_split_disjoint_and_complete(m):
    """train and test never overlap and together cover every row"""
    tr, te = m.train_test_split(50, test_size=0.3, seed=2)
    _cover([np.asarray(tr), np.asarray(te)], 50, "train + test")


def test_split_seeded_shuffle(m):
    """same seed gives the same split; the split is shuffled and depends on the seed"""
    a = m.train_test_split(100, 0.2, seed=7)
    b = m.train_test_split(100, 0.2, seed=7)
    check(np.array_equal(a[1], b[1]), "the same seed must give the same test indices")
    c = m.train_test_split(100, 0.2, seed=8)
    check(not np.array_equal(np.sort(a[1]), np.sort(c[1])), "different seeds should give different test sets")
    check(not np.array_equal(np.sort(a[1]), np.arange(20)),
          "test set is just the first rows; shuffle before splitting")


def test_split_bad_args(m):
    """bad test_size or a split with an empty side raises ValueError"""
    raises(ValueError, m.train_test_split, 10, 0.0)
    raises(ValueError, m.train_test_split, 10, 1.0)
    raises(ValueError, m.train_test_split, 1, 0.5)


def test_kfold_partition(m):
    """k folds; validation folds partition the rows; train is the complement"""
    y = np.random.default_rng(3).integers(0, 3, size=23)
    folds = list(m.stratified_kfold(y, k=4, seed=0))
    check(len(folds) == 4, f"expected 4 folds, got {len(folds)}")
    _cover([np.asarray(v) for _, v in folds], 23, "validation folds")
    for i, (tr, va) in enumerate(folds):
        check(len(np.intersect1d(tr, va)) == 0, f"fold {i}: a validation row also appears in train")
        _cover([np.asarray(tr), np.asarray(va)], 23, f"fold {i} train + val")
        check(np.all(np.diff(va) > 0) and np.all(np.diff(tr) > 0), f"fold {i}: return sorted indices")
    sizes = [len(v) for _, v in folds]
    check(max(sizes) - min(sizes) <= 1, f"fold sizes {sizes} differ by more than 1")


def test_kfold_stratified(m):
    """every class is spread evenly over the validation folds"""
    y = np.array([0] * 40 + [1] * 7 + [2] * 3)
    np.random.default_rng(4).shuffle(y)
    folds = list(m.stratified_kfold(y, k=3, seed=5))
    for c in (0, 1, 2):
        counts = [int(np.sum(y[v] == c)) for _, v in folds]
        check(max(counts) - min(counts) <= 1,
              f"class {c} counts per validation fold are {counts}; stratify so they differ by at most 1")


def test_kfold_string_labels_and_seed(m):
    """works with string labels and is reproducible for a fixed seed"""
    y = np.array(["cat", "dog", "dog", "cat", "bird", "dog", "cat", "dog", "bird", "dog"])
    a = [v.tolist() for _, v in m.stratified_kfold(y, k=2, seed=9)]
    b = [v.tolist() for _, v in m.stratified_kfold(y, k=2, seed=9)]
    check(a == b, "the same seed must give the same folds")
    for v in a:
        check(sorted(set(y[v])) == ["bird", "cat", "dog"], f"each fold should contain every class; got {sorted(set(y[v]))}")


def test_kfold_bad_k_and_input(m):
    """k < 2 or k > len(y) raises ValueError; y is not modified"""
    y = np.array([0, 1, 0, 1])
    raises(ValueError, lambda: list(m.stratified_kfold(y, k=1)))
    raises(ValueError, lambda: list(m.stratified_kfold(y, k=5)))
    unchanged(lambda a: list(m.stratified_kfold(a, k=2, seed=0)), y, what="y")
