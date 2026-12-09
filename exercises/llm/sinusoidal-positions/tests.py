import numpy as np
from aigym.harness import check, close, same_shape


def _ref(n, d, base=10000.0):
    pe = np.zeros((n, d))
    for p in range(n):
        for j in range(d):
            w = base ** (-(2 * (j // 2)) / d)
            pe[p, j] = np.sin(p * w) if j % 2 == 0 else np.cos(p * w)
    return pe


def test_hand_example(m):
    """matches a hand-computed 2 x 4 table"""
    want = np.array([[0.0, 1.0, 0.0, 1.0],
                     [np.sin(1.0), np.cos(1.0), np.sin(0.01), np.cos(0.01)]])
    close(m.sinusoidal_positions(2, 4), want, what="sinusoidal_positions(2, 4)")


def test_shape_and_dtype(m):
    """returns a float array of shape (seq_len, d_model)"""
    pe = m.sinusoidal_positions(5, 8)
    same_shape(pe, (5, 8))
    check(np.asarray(pe).dtype.kind == "f", f"dtype should be float, got {np.asarray(pe).dtype}")
    same_shape(m.sinusoidal_positions(0, 8), (0, 8), what="seq_len=0")


def test_position_zero(m):
    """position 0 is [0, 1, 0, 1, ...] (sin 0, cos 0)"""
    pe = m.sinusoidal_positions(3, 10)
    close(pe[0], np.tile([0.0, 1.0], 5), what="row 0 (even columns are sin, odd are cos)")


def test_pairs_share_a_frequency(m):
    """each (sin, cos) column pair lies on the unit circle"""
    pe = m.sinusoidal_positions(30, 10)
    norms = pe[:, 0::2] ** 2 + pe[:, 1::2] ** 2
    close(norms, np.ones((30, 5)), what="sin^2 + cos^2 of columns (2i, 2i+1)")


def test_matches_reference(m):
    """matches the paper's formula for seq_len=50, d_model=16"""
    close(m.sinusoidal_positions(50, 16), _ref(50, 16), what="table (50, 16)")


def test_odd_d_model(m):
    """odd d_model: the last column is one extra sin"""
    pe = m.sinusoidal_positions(6, 7)
    same_shape(pe, (6, 7), what="table for d_model=7")
    close(pe, _ref(6, 7), what="table (6, 7)")


def test_custom_base(m):
    """honours the base argument"""
    close(m.sinusoidal_positions(10, 6, base=100.0), _ref(10, 6, 100.0), what="base=100")


def test_shift_is_a_rotation(m):
    """moving k positions rotates each (sin, cos) pair by a fixed angle"""
    d, k = 12, 5
    pe = m.sinusoidal_positions(40, d)
    for i in range(d // 2):
        w = 10000.0 ** (-2 * i / d)
        c, s = np.cos(k * w), np.sin(k * w)
        rot = np.array([[c, s], [-s, c]])  # [sin, cos](p+k) = rot @ [sin, cos](p)
        pairs = pe[:, 2 * i: 2 * i + 2]
        close(pairs[k:], pairs[:-k] @ rot.T, atol=1e-9,
              what=f"pair {i}: PE[p+{k}] vs rotation of PE[p]")
