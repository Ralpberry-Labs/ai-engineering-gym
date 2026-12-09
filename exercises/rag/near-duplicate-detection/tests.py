import zlib

import numpy as np
from aigym.harness import check, close

P = 2**31 - 1


def _ref_sig(sh, num_perm, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, P, size=num_perm)
    b = rng.integers(0, P, size=num_perm)
    hs = [zlib.crc32(s.encode("utf-8")) % P for s in sh]
    if not hs:
        return np.full(num_perm, P)
    return np.array([min((int(a[j]) * h + int(b[j])) % P for h in hs) for j in range(num_perm)])


def _text(rng, n):
    vocab = [f"w{i}" for i in range(400)]
    return " ".join(rng.choice(vocab, size=n))


def test_shingles_basic(m):
    """3-word shingles of a short sentence"""
    got = m.shingles("The cat sat on the mat", 3)
    want = {"the cat sat", "cat sat on", "sat on the", "on the mat"}
    check(got == want, f"got {sorted(got)}\n  want {sorted(want)}")


def test_shingles_case_and_edges(m):
    """lowercases, handles short and empty text"""
    check(m.shingles("Hello WORLD hello world", 2) == {"hello world", "world hello"},
          f"shingles must be lowercased; got {m.shingles('Hello WORLD hello world', 2)}")
    check(m.shingles("just two", 5) == {"just two"}, f"fewer than n words: got {m.shingles('just two', 5)}")
    check(m.shingles("  \n ", 3) == set(), "text with no words must give an empty set")


def test_jaccard(m):
    """Jaccard of overlapping, disjoint and empty sets"""
    close(m.jaccard({"x", "y"}, {"y", "z"}), 1 / 3, what="jaccard({x,y},{y,z})")
    close(m.jaccard({"a", "b", "c", "d"}, {"a", "b"}), 0.5, what="jaccard of a set and its half")
    close(m.jaccard({"a"}, {"b"}), 0.0, what="disjoint sets")
    close(m.jaccard(set(), set()), 1.0, what="two empty sets")


def test_signature_exact(m):
    """signature matches the specified hash family exactly"""
    sh = m.shingles("the quick brown fox jumps over the lazy dog", 3)
    for num_perm, seed in ((16, 0), (64, 7)):
        got = np.asarray(m.minhash_signature(sh, num_perm=num_perm, seed=seed))
        check(got.shape == (num_perm,), f"signature shape {got.shape}, want ({num_perm},)")
        check(got.dtype == np.int64, f"signature dtype {got.dtype}, want int64")
        want = _ref_sig(sh, num_perm, seed)
        check(np.array_equal(got, want), f"num_perm={num_perm}, seed={seed}: signature differs\n  got  {got[:4]}\n  want {want[:4]}")
    empty = np.asarray(m.minhash_signature(set(), num_perm=8))
    check(np.array_equal(empty, np.full(8, P)), f"empty set signature should be all P; got {empty}")


def test_signature_estimates_jaccard(m):
    """matching signature positions estimate the true Jaccard"""
    rng = np.random.default_rng(0)
    base = _text(rng, 300).split()
    edited = base[:150] + _text(rng, 60).split() + base[150:260]
    A, B = m.shingles(" ".join(base), 3), m.shingles(" ".join(edited), 3)
    true_j = len(A & B) / len(A | B)
    sa, sb = m.minhash_signature(A, 512, 1), m.minhash_signature(B, 512, 1)
    est = float(np.mean(np.asarray(sa) == np.asarray(sb)))
    check(abs(est - true_j) < 0.08, f"MinHash estimate {est:.3f} is far from the true Jaccard {true_j:.3f}")
    check(np.array_equal(m.minhash_signature(A, 64, 3), m.minhash_signature(set(sorted(A)), 64, 3)),
          "the signature must not depend on the order of the set")


def test_dedupe_keeps_first(m):
    """exact and near copies are dropped, the first copy is kept"""
    docs = ["red green blue", "red green blue", "cyan magenta yellow", "Red Green  Blue"]
    got = [int(i) for i in m.dedupe(docs, threshold=0.8, n=1)]
    check(got == [0, 2], f"got {got}, want [0, 2]")


def test_dedupe_compares_kept_only(m):
    """a doc is compared only with documents that were kept"""
    docs = ["w1 w2 w3 w4 w5", "w1 w2 w3 w4 w6", "w1 w2 w3 w7 w6"]
    got = [int(i) for i in m.dedupe(docs, threshold=0.6, n=1)]
    check(got == [0, 2], f"got {got}, want [0, 2]: doc 2 resembles the dropped doc 1, not the kept doc 0")


def test_dedupe_threshold_inclusive(m):
    """Jaccard equal to the threshold counts as a duplicate"""
    got = [int(i) for i in m.dedupe(["p q r", "p q s", "t u v"], threshold=0.5, n=1)]
    check(got == [0, 2], f"got {got}, want [0, 2]: Jaccard 2/4 = 0.5 >= 0.5")
    rng = np.random.default_rng(5)
    docs = [_text(rng, 40) for _ in range(20)]
    docs += [d + " extra words here" for d in docs[:5]]
    got = [int(i) for i in m.dedupe(docs, threshold=0.7, n=3)]
    check(got == list(range(20)), f"the 5 lightly edited copies should be dropped; kept {got}")
