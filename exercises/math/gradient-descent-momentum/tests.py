import numpy as np
from aigym.harness import check, close, same_shape, raises


def _ref(grad, x0, lr, steps, method, beta=0.9):
    x = np.array(x0, dtype=float)
    v = np.zeros_like(x)
    out = [x.copy()]
    for _ in range(steps):
        if method == "gd":
            x = x - lr * grad(x)
        else:
            look = x - lr * beta * v if method == "nesterov" else x
            v = beta * v + grad(look)
            x = x - lr * v
        out.append(x.copy())
    return np.stack(out)


def _rosen_grad(p):
    x, y = p
    return np.array([-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)])


def test_gd_one_step(m):
    """one plain gradient step on f = sum(x^2)"""
    tr = m.minimize(lambda x: 2 * x, np.array([1.0, -2.0]), lr=0.1, steps=1, method="gd")
    close(tr, np.array([[1.0, -2.0], [0.8, -1.6]]), what="gd trajectory")


def test_momentum_two_steps(m):
    """momentum accumulates the raw gradient: v = beta v + g"""
    tr = m.minimize(lambda x: x, np.array([1.0]), lr=0.1, steps=2, method="momentum")
    close(tr.ravel(), np.array([1.0, 0.9, 0.72]), what="momentum trajectory")


def test_nesterov_two_steps(m):
    """Nesterov takes the gradient at the look-ahead point"""
    tr = m.minimize(lambda x: x, np.array([1.0]), lr=0.1, steps=2, method="nesterov")
    close(tr.ravel(), np.array([1.0, 0.9, 0.729]), what="nesterov trajectory")


def test_trajectory_shape(m):
    """trajectory has steps + 1 rows and starts at x0 (also for steps = 0)"""
    x0 = np.array([3, -1, 2])  # integer start point
    for method in ("gd", "momentum", "nesterov"):
        tr = m.minimize(lambda x: x, x0, lr=0.5, steps=4, method=method)
        same_shape(tr, (5, 3), what=f"trajectory ({method}, steps=4)")
        close(tr[0], x0.astype(float), what=f"row 0 ({method})")
        same_shape(m.minimize(lambda x: x, x0, lr=0.5, steps=0, method=method), (1, 3),
                   what=f"trajectory ({method}, steps=0)")


def test_matches_reference(m):
    """all three methods match the update rules on a random quadratic"""
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(4, 4))
    A = Q @ Q.T + np.eye(4)
    b = rng.normal(size=4)
    grad = lambda x: A @ x - b
    x0 = rng.normal(size=4)
    lr = 0.5 / np.linalg.eigvalsh(A).max()
    for method in ("gd", "momentum", "nesterov"):
        got = m.minimize(grad, x0, lr, 40, method=method, beta=0.8)
        close(got, _ref(grad, x0, lr, 40, method, beta=0.8), what=f"{method} trajectory")


def test_narrow_bowl(m):
    """momentum and Nesterov beat plain GD on an ill-conditioned bowl"""
    A = np.array([1.0, 50.0])
    grad = lambda x: A * x
    x0 = np.array([1.0, 1.0])
    end = {k: np.linalg.norm(m.minimize(grad, x0, 0.019, 100, method=k)[-1])
           for k in ("gd", "momentum", "nesterov")}
    check(end["gd"] > 0.1, f"plain GD should still be far from 0 after 100 steps, got {end['gd']:.3g}")
    check(end["momentum"] < 0.01, f"momentum should end within 0.01 of the minimum, got {end['momentum']:.3g}")
    check(end["nesterov"] < 0.01, f"Nesterov should end within 0.01 of the minimum, got {end['nesterov']:.3g}")


def test_rosenbrock(m):
    """momentum and Nesterov reach the Rosenbrock minimum at (1, 1)"""
    x0 = np.array([-1.2, 1.0])
    for method in ("momentum", "nesterov"):
        end = m.minimize(_rosen_grad, x0, 1e-3, 3000, method=method)[-1]
        close(end, np.array([1.0, 1.0]), atol=1e-3, rtol=0, what=f"{method} end point on Rosenbrock")
    gd = m.minimize(_rosen_grad, x0, 1e-3, 3000, method="gd")
    close(gd, _ref(_rosen_grad, x0, 1e-3, 3000, "gd"), rtol=1e-6, atol=1e-9, what="gd trajectory on Rosenbrock")


def test_unknown_method(m):
    """an unknown method raises ValueError"""
    raises(ValueError, m.minimize, lambda x: x, np.array([1.0]), 0.1, 3, method="adam")


def test_x0_untouched(m):
    """does not modify x0"""
    x0 = np.array([0.5, -0.25])
    keep = x0.copy()
    for method in ("gd", "momentum", "nesterov"):
        m.minimize(lambda x: 2 * x, x0, 0.1, 5, method=method)
        check(np.array_equal(x0, keep), f"minimize(method={method!r}) changed x0 in place; work on a copy")
