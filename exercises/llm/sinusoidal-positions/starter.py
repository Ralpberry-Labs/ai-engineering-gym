import numpy as np


def sinusoidal_positions(seq_len, d_model, base=10000.0):
    """Sinusoidal position table of shape (seq_len, d_model), float64.

    Column 2i holds sin(pos * w_i) and column 2i+1 holds cos(pos * w_i),
    with w_i = base ** (-2i / d_model).
    """
    raise NotImplementedError
