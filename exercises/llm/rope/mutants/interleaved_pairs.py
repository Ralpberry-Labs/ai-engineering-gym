import numpy as np


def apply_rope(x, positions, base=10000.0):
    """Rotary position embedding, "rotate half" layout (Llama / Hugging Face).

    x: (batch, heads, seq, head_dim) queries or keys. head_dim must be even.
    positions: (seq,) shared by the batch, or (batch, seq) per sequence.
    Dimension i is paired with dimension i + head_dim // 2 and rotated by
    the angle pos * base ** (-2i / head_dim). Returns a new array, same shape.
    """
    x = np.asarray(x, dtype=np.float64)
    d = x.shape[-1]
    if d % 2:
        raise ValueError(f"head_dim must be even, got {d}")
    half = d // 2
    inv_freq = base ** (-2.0 * np.arange(half) / d)
    angles = np.asarray(positions, dtype=np.float64)[..., None] * inv_freq
    if angles.ndim == 3:            # (batch, seq, half) -> (batch, 1, seq, half)
        angles = angles[:, None]
    cos, sin = np.cos(angles), np.sin(angles)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x2 * cos + x1 * sin
    return out
