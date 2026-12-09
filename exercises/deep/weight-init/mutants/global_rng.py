import numpy as np


def xavier_uniform(fan_in, fan_out, rng, gain=1.0):
    """(fan_in, fan_out) weights from U(-a, a), a = gain * sqrt(6 / (fan_in + fan_out))."""
    a = gain * np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-a, a, size=(fan_in, fan_out))


def he_normal(fan_in, fan_out, rng):
    """(fan_in, fan_out) weights from N(0, 2 / fan_in)."""
    std = np.sqrt(2.0 / fan_in)
    return np.random.normal(0.0, std, size=(fan_in, fan_out))
