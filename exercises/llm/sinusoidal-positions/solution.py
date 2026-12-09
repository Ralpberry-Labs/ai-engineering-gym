import numpy as np


def sinusoidal_positions(seq_len, d_model, base=10000.0):
    """Sinusoidal position table of shape (seq_len, d_model), float64.

    Column 2i holds sin(pos * w_i) and column 2i+1 holds cos(pos * w_i),
    with w_i = base ** (-2i / d_model).
    """
    n_freq = (d_model + 1) // 2  # an odd d_model gets one extra sin column
    freqs = base ** (-2.0 * np.arange(n_freq) / d_model)
    angles = np.arange(seq_len, dtype=np.float64)[:, None] * freqs[None, :]
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles[:, : d_model // 2])
    return pe
