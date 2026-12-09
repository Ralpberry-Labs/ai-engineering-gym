import numpy as np


def numerical_gradient(f, x, eps=1e-5):
    """Central-difference gradient of scalar function f at array x.

    Returns a float array with the same shape as x. Does not modify x.
    """
    raise NotImplementedError


def rel_error(a, b, eps=1e-12):
    """||a - b|| / max(||a|| + ||b||, eps) using L2 norms over all entries."""
    raise NotImplementedError


def gradcheck(f, x, analytic, eps=1e-5, tol=1e-6):
    """Compare an analytic gradient with the numerical one.

    Returns (ok, err): err is rel_error(analytic, numerical), ok is err < tol.
    """
    raise NotImplementedError
