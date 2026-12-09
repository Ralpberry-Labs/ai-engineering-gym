import numpy as np


def xavier_uniform(fan_in, fan_out, rng, gain=1.0):
    """(fan_in, fan_out) weights from U(-a, a), a = gain * sqrt(6 / (fan_in + fan_out))."""
    raise NotImplementedError


def he_normal(fan_in, fan_out, rng):
    """(fan_in, fan_out) weights from N(0, 2 / fan_in)."""
    raise NotImplementedError
