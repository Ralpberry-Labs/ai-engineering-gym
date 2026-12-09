from aigym.harness import check, raises


def _ref(words, size, overlap):
    out, start = [], 0
    while True:
        out.append(words[start:start + size])
        if start + size >= len(words):
            return out
        start += size - overlap


def test_small_example(m):
    """7 words, size 3, overlap 1 gives three chunks"""
    got = m.chunk_text("a b c d e f g", 3, 1)
    check(got == ["a b c", "c d e", "e f g"], f"got {got!r}, want ['a b c', 'c d e', 'e f g']")


def test_no_overlap(m):
    """overlap 0 tiles the text; the last chunk may be short"""
    got = m.chunk_text("a b c d e f g", 3, 0)
    check(got == ["a b c", "d e f", "g"], f"got {got!r}, want ['a b c', 'd e f', 'g']")


def test_no_redundant_tail(m):
    """stops once a chunk reaches the last word"""
    got = m.chunk_text("w0 w1 w2 w3 w4 w5", 4, 2)
    check(got == ["w0 w1 w2 w3", "w2 w3 w4 w5"],
          f"got {got!r}; a last chunk like 'w4 w5' repeats words the previous chunk already has")


def test_any_whitespace(m):
    """splits on tabs, newlines and runs of spaces"""
    got = m.chunk_text("  alpha\tbeta\n\ngamma   delta ", 2, 0)
    check(got == ["alpha beta", "gamma delta"],
          f"got {got!r}; split on any whitespace and join with one space")


def test_empty_text(m):
    """text with no words returns an empty list"""
    for t in ("", "   ", "\n\t "):
        got = m.chunk_text(t, 3, 1)
        check(got == [], f"chunk_text({t!r}) returned {got!r}, want []")


def test_short_text(m):
    """fewer words than size gives one chunk"""
    got = m.chunk_text("only three words", 10, 4)
    check(got == ["only three words"], f"got {got!r}")


def test_invariants_random(m):
    """long text: sizes, shared words and full coverage are right"""
    import random
    r = random.Random(7)
    words = [f"t{r.randrange(50)}x{i}" for i in range(997)]
    text = " ".join(words)
    for size, overlap in [(50, 10), (64, 0), (7, 6), (1, 0), (100, 33)]:
        got = m.chunk_text(text, size, overlap)
        want = [" ".join(c) for c in _ref(words, size, overlap)]
        check(len(got) == len(want), f"size={size}, overlap={overlap}: {len(got)} chunks, want {len(want)}")
        check(got == want, f"size={size}, overlap={overlap}: chunks differ from the expected sliding window")


def test_bad_arguments(m):
    """raises ValueError for size < 1 or overlap >= size"""
    raises(ValueError, m.chunk_text, "a b c", 3, 3, msg="overlap == size must raise ValueError")
    raises(ValueError, m.chunk_text, "a b c", 3, 5, msg="overlap > size must raise ValueError")
    raises(ValueError, m.chunk_text, "a b c", 0, 0, msg="size 0 must raise ValueError")
