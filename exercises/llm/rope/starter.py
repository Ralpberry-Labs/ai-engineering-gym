import numpy as np


def apply_rope(x, positions, base=10000.0):
    """Rotary position embedding, "rotate half" layout (Llama / Hugging Face).

    x: (batch, heads, seq, head_dim) queries or keys. head_dim must be even.
    positions: (seq,) shared by the batch, or (batch, seq) per sequence.
    Dimension i is paired with dimension i + head_dim // 2 and rotated by
    the angle pos * base ** (-2i / head_dim). Returns a new array, same shape.
    """
    raise NotImplementedError
