import numpy as np
from aigym.harness import check, close, same_shape, unchanged


def _ref(X, y, alpha):
    classes = np.unique(y)
    prior = np.array([np.mean(y == c) for c in classes])
    N = np.array([X[y == c].sum(0) for c in classes]) + alpha
    theta = N / N.sum(1, keepdims=True)
    return classes, np.log(prior), np.log(theta)


def _corpus(seed, n=80, V=30):
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(n) < 0.7, "news", np.where(rng.random(n) < 0.5, "sport", "tech"))
    rates = {"news": rng.random(V), "sport": rng.random(V), "tech": rng.random(V)}
    X = np.array([rng.poisson(rates[c] * 2) for c in y])
    return X, y


def test_tiny_example(m):
    """parameters and predictions on the worked example"""
    X = np.array([[2, 1, 0], [0, 1, 3]])
    nb = m.MultinomialNB(alpha=1.0).fit(X, np.array(["spam", "ham"]))
    check(list(nb.classes_) == ["ham", "spam"], f"classes_ should be sorted labels, got {list(nb.classes_)}")
    close(nb.class_log_prior_, np.log([0.5, 0.5]), what="class_log_prior_")
    close(np.exp(nb.feature_log_prob_), np.array([[1 / 7, 2 / 7, 4 / 7], [3 / 6, 2 / 6, 1 / 6]]),
          what="exp(feature_log_prob_)")
    got = nb.predict(np.array([[3, 0, 0], [0, 0, 1]]))
    check(list(got) == ["spam", "ham"], f"predict: got {list(got)}, want ['spam', 'ham']")


def test_distributions(m):
    """shapes are right and every class's word probabilities sum to 1"""
    X, y = _corpus(0)
    nb = m.MultinomialNB(alpha=1.0).fit(X, y)
    same_shape(nb.class_log_prior_, (3,), what="class_log_prior_")
    same_shape(nb.feature_log_prob_, (3, 30), what="feature_log_prob_")
    close(np.exp(nb.class_log_prior_).sum(), 1.0, what="sum of class priors")
    close(np.exp(nb.feature_log_prob_).sum(axis=1), np.ones(3),
          what="per-class sum of word probabilities (denominator needs alpha * V)")


def test_matches_reference(m):
    """parameters, joint log likelihood and predictions match a reference"""
    X, y = _corpus(1)
    nb = m.MultinomialNB(alpha=0.5).fit(X, y)
    classes, lp, lt = _ref(X, y, 0.5)
    close(nb.class_log_prior_, lp, what="class_log_prior_")
    close(nb.feature_log_prob_, lt, what="feature_log_prob_ (alpha=0.5)")
    Xq, _ = _corpus(2, n=25)
    jll = Xq @ lt.T + lp
    close(nb.joint_log_likelihood(Xq), jll, what="joint_log_likelihood")
    got = np.asarray(nb.predict(Xq))
    check(np.array_equal(got, classes[jll.argmax(1)]), "predict does not pick the class with the highest joint log likelihood")


def test_unseen_word(m):
    """a word never seen in a class does not zero out that class"""
    X = np.array([[3, 0], [2, 0], [0, 4]])
    y = np.array([0, 0, 1])
    nb = m.MultinomialNB(alpha=1.0).fit(X, y)
    check(np.all(np.isfinite(nb.feature_log_prob_)), "feature_log_prob_ has -inf; apply Laplace smoothing (alpha)")
    jll = nb.joint_log_likelihood(np.array([[5, 1]]))
    check(np.all(np.isfinite(jll)), "joint log likelihood is -inf for a document with an unseen word")
    check(list(nb.predict(np.array([[5, 1]]))) == [0], "5 x word0 + 1 x word1 should still be class 0")


def test_prior_decides_empty_doc(m):
    """with no words, the class prior decides"""
    X = np.array([[1, 1], [1, 1], [1, 1], [1, 1]])
    y = np.array([7, 7, 7, 2])
    nb = m.MultinomialNB().fit(X, y)
    close(nb.joint_log_likelihood(np.zeros((1, 2))), np.log([[0.25, 0.75]]), what="jll of an empty document")
    check(list(nb.predict(np.array([[0, 0], [2, 2]]))) == [7, 7], "with equal word evidence the more common class (7) must win")


def test_long_document_stays_finite(m):
    """log posteriors stay finite and normalized for very long documents"""
    X, y = _corpus(3)
    nb = m.MultinomialNB().fit(X, y)
    Xq = _corpus(4, n=5)[0] * 2000  # tens of thousands of words per document
    lp = nb.predict_log_proba(Xq)
    same_shape(lp, (5, 3), what="predict_log_proba")
    check(np.all(np.isfinite(lp)), "predict_log_proba has nan/inf for long documents; normalize with log-sum-exp")
    mx = lp.max(1, keepdims=True)
    close((mx + np.log(np.exp(lp - mx).sum(1, keepdims=True)))[:, 0], np.zeros(5), what="logsumexp of each row")
    small = nb.predict_log_proba(_corpus(5, n=4)[0])
    close(np.exp(small).sum(1), np.ones(4), what="posterior sums for short documents")


def test_inputs_untouched(m):
    """does not modify X or y"""
    X, y = _corpus(6, n=20)
    y_copy = y.copy()
    nb = m.MultinomialNB()
    unchanged(lambda a: nb.fit(a, y), X, what="X")
    check(np.array_equal(y, y_copy), "fit changed y in place")
    unchanged(nb.predict_log_proba, X)
