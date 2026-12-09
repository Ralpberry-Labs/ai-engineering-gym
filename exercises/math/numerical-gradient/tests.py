import numpy as np
from aigym.harness import check, close, same_shape


def test_quadratic_small(m):
    """gradient of sum(x**2) is 2x"""
    g = m.numerical_gradient(lambda x: np.sum(x ** 2), np.array([1.0, -2.0, 3.0]))
    close(g, np.array([2.0, -4.0, 6.0]), rtol=1e-6, what="numerical_gradient")


def test_any_shape(m):
    """works for a 3-D input and returns the same shape"""
    rng = np.random.default_rng(0)
    w = rng.normal(size=(2, 3, 4))
    x = rng.normal(size=(2, 3, 4))
    g = m.numerical_gradient(lambda z: np.sum(np.sin(z) * w), x)
    same_shape(g, x.shape, what="gradient")
    close(g, np.cos(x) * w, rtol=1e-6, atol=1e-8, what="gradient of sum(sin(x) * w)")


def test_central_difference(m):
    """uses the central difference (O(eps^2) error), not a one-sided one"""
    x = np.array([1.0, 2.0])
    g = m.numerical_gradient(lambda z: np.sum(z ** 3), x, eps=1e-3)
    # Central difference on z**3 gives 3 z^2 + eps^2 exactly; one-sided is off by ~3 z eps.
    close(g, 3 * x ** 2, rtol=0, atol=1e-5,
          what="gradient of sum(x**3) with eps=1e-3 (one-sided differences are off by ~1e-2)")


def test_integer_input(m):
    """an integer array still gives the right gradient"""
    g = m.numerical_gradient(lambda z: np.sum(z ** 2), np.array([1, 2, 3]))
    close(g, np.array([2.0, 4.0, 6.0]), rtol=1e-6, what="gradient at int array [1, 2, 3]")


def test_one_entry_at_a_time(m):
    """each call to f sees x with exactly one entry nudged, and x is not modified"""
    x0 = np.array([[0.5, -1.0], [2.0, 3.0]])
    x = x0.copy()
    bad = []

    def f(z):
        changed = int(np.sum(np.abs(z - x0) > 1e-12))
        if changed != 1:
            bad.append(changed)
        return float(np.prod(z))

    g = m.numerical_gradient(f, x)
    if bad:
        check(False, f"f saw {bad[0]} changed entries in one call; restore each entry "
                     "to its old value before nudging the next one")
    check(np.array_equal(x, x0), "numerical_gradient changed the caller's x; work on a copy")
    want = np.array([[-6.0, 3.0], [-1.5, -1.0]])  # d/dx_i prod(x) = prod / x_i
    close(g, want, rtol=1e-6, what="gradient of prod(x)")


def test_rel_error(m):
    """rel_error is 0 for equal or all-zero arrays and matches the formula"""
    a = np.array([1.0, 2.0])
    b = np.array([1.0, 2.2])
    want = 0.2 / (np.sqrt(5.0) + np.sqrt(1.0 + 4.84))
    close(m.rel_error(a, b), want, what="rel_error([1,2], [1,2.2])")
    close(m.rel_error(a, a), 0.0, what="rel_error(a, a)")
    close(m.rel_error(np.zeros(3), np.zeros(3)), 0.0, what="rel_error(zeros, zeros)")


def test_gradcheck_accepts(m):
    """gradcheck passes a correct analytic gradient"""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 2))
    ok, err = m.gradcheck(lambda z: np.sum(np.tanh(z)), x, 1 - np.tanh(x) ** 2)
    check(bool(ok), f"gradcheck rejected a correct gradient (err={err:.3g})")
    check(err < 1e-8, f"err should be tiny for a correct gradient, got {err:.3g}")


def test_gradcheck_rejects(m):
    """gradcheck fails a gradient with one wrong sign"""
    rng = np.random.default_rng(2)
    x = rng.normal(size=5)
    wrong = 2 * x
    wrong[3] = -wrong[3]
    ok, err = m.gradcheck(lambda z: np.sum(z ** 2), x, wrong)
    check(not ok, f"gradcheck accepted a wrong gradient (err={err:.3g})")
    want = m.rel_error(wrong, 2 * x)
    close(err, want, rtol=1e-4, what="err returned by gradcheck")
