import numpy as np
from aigym.harness import check, close, same_shape, raises, unchanged


def _ref(x, pos, base=10000.0):
    b, h, t, d = x.shape
    pos = np.broadcast_to(np.asarray(pos, float), (b, t))
    out = np.empty_like(x)
    half = d // 2
    for bi in range(b):
        for ti in range(t):
            for i in range(half):
                a = pos[bi, ti] * base ** (-2 * i / d)
                c, s = np.cos(a), np.sin(a)
                u, v = x[bi, :, ti, i], x[bi, :, ti, i + half]
                out[bi, :, ti, i] = u * c - v * s
                out[bi, :, ti, i + half] = v * c + u * s
    return out


def test_hand_example(m):
    """rotates a tiny vector at position 3 as expected"""
    x = np.array([1.0, 0.0, 0.0, 1.0]).reshape(1, 1, 1, 4)
    want = np.array([np.cos(3), -np.sin(0.03), np.sin(3), np.cos(0.03)]).reshape(1, 1, 1, 4)
    close(m.apply_rope(x, np.array([3])), want,
          what="apply_rope([1,0,0,1], pos=3) (pairs are (0,2) and (1,3))")


def test_two_dim_turns_forward(m):
    """with head_dim=2, [1, 0] at position p becomes [cos p, sin p]"""
    x = np.array([1.0, 0.0]).reshape(1, 1, 1, 2)
    for p in (1, 2, 5):
        close(m.apply_rope(x, np.array([p])).ravel(), np.array([np.cos(p), np.sin(p)]),
              what=f"[1, 0] at position {p} (a positive angle turns x toward y)")


def test_position_zero_is_identity(m):
    """position 0 leaves the vector unchanged"""
    x = np.random.default_rng(0).normal(size=(2, 3, 1, 8))
    close(m.apply_rope(x, np.array([0])), x, what="apply_rope at position 0")


def test_matches_reference(m):
    """matches a loop reference on (2, 3, 5, 8)"""
    x = np.random.default_rng(1).normal(size=(2, 3, 5, 8))
    pos = np.arange(5)
    got = m.apply_rope(x, pos)
    same_shape(got, x.shape)
    close(got, _ref(x, pos), what="rotated q")


def test_per_sequence_positions(m):
    """positions of shape (batch, seq), e.g. left-padded batches"""
    x = np.random.default_rng(2).normal(size=(3, 2, 4, 6))
    pos = np.array([[0, 1, 2, 3], [5, 6, 7, 8], [0, 0, 1, 2]])
    close(m.apply_rope(x, pos), _ref(x, pos), what="rope with (batch, seq) positions")


def test_preserves_length(m):
    """rotation keeps every vector's length"""
    x = np.random.default_rng(3).normal(size=(1, 2, 6, 16))
    y = m.apply_rope(x, np.arange(10, 16))
    close(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), what="vector norms")


def test_score_depends_on_offset_only(m):
    """q.k is the same for positions (m, n) and (m+s, n+s)"""
    rng = np.random.default_rng(4)
    q = rng.normal(size=(1, 1, 1, 8))
    k = rng.normal(size=(1, 1, 1, 8))

    def score(pm, pn):
        return float(np.sum(m.apply_rope(q, np.array([pm])) * m.apply_rope(k, np.array([pn]))))

    for pm, pn, s in [(2, 9, 5), (7, 3, 40), (0, 0, 13)]:
        close(score(pm + s, pn + s), score(pm, pn), what=f"score at ({pm}+{s}, {pn}+{s}) vs ({pm}, {pn})")
    s0, s1 = score(0, 0), score(0, 4)
    check(abs(s0 - s1) > 1e-6, "q.k should change when the offset between q and k changes")


def test_odd_head_dim_and_input(m):
    """odd head_dim raises ValueError; the input is not modified"""
    raises(ValueError, m.apply_rope, np.zeros((1, 1, 2, 5)), np.arange(2),
           msg="head_dim=5 is odd: raise ValueError")
    x = np.random.default_rng(5).normal(size=(1, 2, 3, 4))
    unchanged(lambda a: m.apply_rope(a, np.arange(3)), x, what="x")
