import numpy as np
from aigym.harness import check, close, same_shape, unchanged, gradcheck


def _ref(z, a, G, normalize=True, eps=1e-8):
    A = G - G.mean()
    if normalize:
        A = A / (A.std() + eps)
    s = z - z.max(1, keepdims=True)
    lp = s - np.log(np.exp(s).sum(1, keepdims=True))
    return -np.mean(A * lp[np.arange(len(a)), a])


def test_small_example(m):
    """two equal-logit rows, by hand"""
    loss, d = m.reinforce_loss(np.zeros((2, 2)), np.array([0, 1]), np.array([3.0, 1.0]),
                               normalize=False)
    close(loss, 0.0, what="loss")
    close(d, np.array([[-0.25, 0.25], [-0.25, 0.25]]), what="dlogits")


def test_shapes_and_types(m):
    """loss is a float, dlogits has the logits' shape"""
    rng = np.random.default_rng(0)
    loss, d = m.reinforce_loss(rng.normal(size=(5, 3)), rng.integers(0, 3, 5), rng.normal(size=5))
    check(isinstance(loss, float), f"loss must be a Python float, got {type(loss).__name__}")
    same_shape(d, (5, 3), what="dlogits")


def test_random_loss(m):
    """loss matches the reference with and without normalization"""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(8, 4)) * 2
    a = rng.integers(0, 4, 8)
    G = rng.normal(5.0, 3.0, size=8)
    close(m.reinforce_loss(z, a, G)[0], _ref(z, a, G), what="loss (normalized)")
    close(m.reinforce_loss(z, a, G, normalize=False)[0], _ref(z, a, G, False), what="loss (not normalized)")


def test_gradient(m):
    """dlogits matches the numerical gradient"""
    rng = np.random.default_rng(2)
    z = rng.normal(size=(6, 5))
    a = rng.integers(0, 5, 6)
    G = rng.normal(size=6)
    _, d = m.reinforce_loss(z, a, G)
    gradcheck(lambda x: _ref(x, a, G), z, d, what="dlogits")


def test_constant_returns(m):
    """equal returns give zero loss and zero gradient (the baseline removes them)"""
    rng = np.random.default_rng(3)
    z = rng.normal(size=(4, 3))
    loss, d = m.reinforce_loss(z, np.array([0, 1, 2, 0]), np.full(4, 7.0), normalize=False)
    close(loss, 0.0, what="loss")
    close(d, np.zeros((4, 3)), what="dlogits")
    loss, d = m.reinforce_loss(z[:1], np.array([2]), np.array([5.0]))
    close(loss, 0.0, what="loss with B=1")
    close(d, np.zeros((1, 3)), what="dlogits with B=1")


def test_huge_logits(m):
    """stays finite with logits in the thousands"""
    z = np.array([[1000.0, 0.0, -1000.0], [2000.0, 2001.0, 1999.0]])
    a = np.array([1, 0])
    G = np.array([1.0, 0.0])
    loss, d = m.reinforce_loss(z, a, G)
    close(loss, _ref(z, a, G), what="loss with huge logits")
    check(np.all(np.isfinite(d)), "dlogits has nan/inf for huge logits")


def test_inputs_untouched(m):
    """does not modify logits, actions or returns"""
    rng = np.random.default_rng(4)
    unchanged(m.reinforce_loss, rng.normal(size=(3, 2)), np.array([0, 1, 1]), rng.normal(size=3))
