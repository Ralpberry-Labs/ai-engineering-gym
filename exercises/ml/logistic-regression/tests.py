import numpy as np
from aigym.harness import check, close, same_shape, unchanged, gradcheck


def _blobs(seed, n=100, d=2):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(float)
    X = rng.normal(size=(n, d)) + np.where(y[:, None] == 1, 1.5, -1.5)
    return X, y


def _ref_fit(X, y, lr, epochs, l2):
    w, b, n = np.zeros(X.shape[1]), 0.0, len(y)
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w, b = w - lr * (X.T @ (p - y) / n + l2 * w), b - lr * np.mean(p - y)
    return w, b


def test_sigmoid(m):
    """sigmoid is correct, symmetric and stable for huge inputs"""
    z = np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0])
    s = m.sigmoid(z)
    same_shape(s, z.shape, what="sigmoid output")
    close(s, np.array([0.0, 1 / (1 + np.e ** 2), 0.5, 1 / (1 + np.e ** -2), 1.0]), what="sigmoid")
    zz = np.random.default_rng(0).normal(size=(3, 4)) * 5
    close(m.sigmoid(zz) + m.sigmoid(-zz), np.ones((3, 4)), what="sigmoid(z) + sigmoid(-z)")


def test_tiny_example(m):
    """loss is log 2 and the gradient is X^T(0.5 - y)/n at zero weights"""
    X = np.array([[1.0], [-1.0]])
    y = np.array([1.0, 0.0])
    loss, dw, db = m.loss_and_grad(X, y, np.zeros(1), 0.0)
    close(loss, np.log(2.0), what="loss at w=0, b=0")
    close(dw, np.array([-0.5]), what="dw")
    close(db, 0.0, atol=1e-12, what="db")


def test_gradient_matches_numerical(m):
    """dw and db match a numerical gradient, with L2 on"""
    X, y = _blobs(1, n=15, d=3)
    rng = np.random.default_rng(2)
    w, b = rng.normal(size=3), 0.7
    _, dw, db = m.loss_and_grad(X, y, w, b, l2=0.3)
    same_shape(dw, (3,), what="dw")
    gradcheck(lambda v: m.loss_and_grad(X, y, v, b, l2=0.3)[0], w, dw, what="dw")
    gradcheck(lambda v: m.loss_and_grad(X, y, w, float(v[0]), l2=0.3)[0],
              np.array([b]), np.array([db]), what="db")


def test_loss_stable_for_huge_logits(m):
    """loss stays finite and exact when logits are in the thousands"""
    X = np.array([[1000.0], [-1000.0], [3.0]])
    y = np.array([0.0, 1.0, 1.0])
    loss, dw, db = m.loss_and_grad(X, y, np.ones(1), 0.0)
    want = (1000.0 + 1000.0 + np.log1p(np.exp(-3.0))) / 3
    close(loss, want, what="loss with two confidently wrong predictions (use the logit form)")
    check(np.all(np.isfinite(dw)) and np.isfinite(db), "gradient has nan/inf for huge logits")


def test_l2_skips_bias(m):
    """the L2 penalty applies to w only, never to b"""
    X, y = _blobs(3, n=20, d=2)
    w, b = np.array([0.5, -2.0]), 4.0
    l0, dw0, db0 = m.loss_and_grad(X, y, w, b, l2=0.0)
    l1, dw1, db1 = m.loss_and_grad(X, y, w, b, l2=0.2)
    close(l1 - l0, 0.5 * 0.2 * np.sum(w ** 2), what="loss(l2=0.2) - loss(l2=0); should be (l2/2)*||w||^2")
    close(dw1 - dw0, 0.2 * w, what="dw(l2) - dw(0); should be l2 * w")
    close(db1, db0, what="db with L2 on; the bias must not be penalised")


def test_fit_matches_reference(m):
    """fit follows plain gradient descent and separates two blobs"""
    X, y = _blobs(4)
    w, b = m.fit(X, y, lr=0.5, epochs=150, l2=0.01)
    rw, rb = _ref_fit(X, y, 0.5, 150, 0.01)
    close(w, rw, rtol=1e-6, atol=1e-8, what="w after fit")
    close(b, rb, rtol=1e-6, atol=1e-8, what="b after fit")
    acc = np.mean(m.predict(X, w, b) == y)
    check(acc > 0.9, f"training accuracy is only {acc:.2f}; expected > 0.9 on separable blobs")


def test_predict(m):
    """predict thresholds the probability (not the logit) and returns ints"""
    X = np.array([[0.2], [0.0], [-0.3], [3.0]])
    w, b = np.ones(1), 0.0
    p = m.predict_proba(X, w, b)
    same_shape(p, (4,), what="predict_proba")
    close(p, 1 / (1 + np.exp(-X[:, 0])), what="predict_proba")
    yhat = m.predict(X, w, b)
    check(np.issubdtype(np.asarray(yhat).dtype, np.integer), "predict must return integer labels")
    check(list(yhat) == [1, 1, 0, 1], f"predict at threshold 0.5: got {list(yhat)}, want [1, 1, 0, 1]")
    yhat9 = m.predict(X, w, b, threshold=0.9)
    check(list(yhat9) == [0, 0, 0, 1], f"predict at threshold 0.9: got {list(yhat9)}, want [0, 0, 0, 1]")


def test_inputs_untouched(m):
    """does not modify X, y or w"""
    X, y = _blobs(5, n=10)
    w = np.array([0.1, 0.2])
    unchanged(lambda a, c, v: m.loss_and_grad(a, c, v, 0.0, l2=0.1), X, y, w)
    unchanged(lambda a, c: m.fit(a, c, epochs=3), X, y)
