import numpy as np


def numerical_gradient(f, x, eps=1e-5):
    """Central-difference gradient of scalar function f at array x.

    Returns a float array with the same shape as x. Does not modify x.
    """
    x = np.array(x, dtype=float)  # private float copy: safe to nudge in place
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        f_plus = float(f(x))
        x[i] = old - eps
        f_minus = float(f(x))
        x[i] = old  # restore before moving to the next entry
        grad[i] = (f_plus - f_minus) / (2.0 * eps)
    return grad


def rel_error(a, b, eps=1e-12):
    """||a - b|| / max(||a|| + ||b||, eps) using L2 norms over all entries."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    num = np.sqrt(np.sum((a - b) ** 2))
    den = np.sqrt(np.sum(a * a)) + np.sqrt(np.sum(b * b))
    return float(num / max(den, eps))


def gradcheck(f, x, analytic, eps=1e-5, tol=1e-6):
    """Compare an analytic gradient with the numerical one.

    Returns (ok, err): err is rel_error(analytic, numerical), ok is err < tol.
    """
    err = rel_error(analytic, numerical_gradient(f, x, eps))
    return err < tol, err
