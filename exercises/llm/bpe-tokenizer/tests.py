from collections import Counter

import numpy as np
from aigym.harness import check


def _ref_train(text, n):
    ids = list(text.encode("utf-8"))
    merges = []
    for k in range(n):
        c = Counter(zip(ids, ids[1:]))
        if not c:
            break
        best = max(c.values())
        if best < 2:
            break
        pair = sorted(p for p in c if c[p] == best)[0]
        merges.append(pair)
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(256 + k)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return merges


def _pairs(merges):
    return [tuple(int(v) for v in p) for p in merges]


def test_hand_example(m):
    """learns the right merges on 'aaabdaaabac'"""
    got = _pairs(m.train_bpe("aaabdaaabac", 3))
    want = [(97, 97), (97, 98), (256, 257)]
    check(got == want, f"merges: got {got}, want {want}. Merge 1 is (a, a) with count 4; "
          f"merge 2 is a tie between (256, a) and (a, b), so the smaller pair (97, 98) wins")


def test_encode_training_text(m):
    """encoding the training text uses the learned merges"""
    merges = [(97, 97), (97, 98), (256, 257)]
    got = [int(t) for t in m.encode("aaabdaaabac", merges)]
    want = [258, 100, 258, 97, 99]
    check(got == want, f"encode: got {got}, want {want}")


def test_runs_merge_without_overlap(m):
    """a run like 'aaaaa' merges as (aa)(aa)a, never reusing a byte"""
    got = [int(t) for t in m.encode("aaaaa", [(97, 97)])]
    check(got == [256, 256, 97], f"encode('aaaaa') with merge (a, a): got {got}, want [256, 256, 97]. "
          f"After merging positions i and i+1, skip past both")


def test_merges_apply_in_rank_order(m):
    """encode applies merges in the order they were learned"""
    merges = [(98, 99), (97, 98)]  # 'bc' first, so 'ab' never gets a chance in 'abc'
    got = [int(t) for t in m.encode("abc", merges)]
    check(got == [97, 256], f"encode('abc') with merges [(b,c), (a,b)]: got {got}, want [97, 256]")


def test_matches_reference_on_random_text(m):
    """same merges as a reference trainer on random text"""
    rng = np.random.default_rng(0)
    for trial in range(4):
        text = "".join(rng.choice(list("abcd "), size=120))
        got = _pairs(m.train_bpe(text, 12))
        want = _ref_train(text, 12)
        check(got == want, f"text #{trial}: got merges {got[:6]}..., want {want[:6]}... "
              f"(highest count wins, ties go to the smallest pair)")


def test_stops_when_nothing_repeats(m):
    """stops early when no pair occurs twice"""
    got = _pairs(m.train_bpe("abcdef", 10))
    check(got == [], f"train_bpe('abcdef', 10): got {got}, want []. A pair seen once saves nothing")
    got = _pairs(m.train_bpe("abab", 10))
    check(got == [(97, 98)], f"train_bpe('abab', 10): got {got}, want [(97, 98)]")
    check(_pairs(m.train_bpe("", 5)) == [], "empty text must give no merges")


def test_unicode_round_trip(m):
    """decode(encode(text)) == text for accents, CJK and emoji"""
    corpus = "naïve café über déjà vu 東京 東京 🙂🙂 the the the"
    merges = m.train_bpe(corpus, 20)
    for text in [corpus, "déjà 東京🙂", "", "plain ascii"]:
        ids = m.encode(text, merges)
        back = m.decode(ids, merges)
        check(back == text, f"round trip of {text!r} gave {back!r}. Join the token bytes "
              f"first, then decode the whole byte string as UTF-8")
    check(len(m.encode(corpus, merges)) < len(corpus.encode("utf-8")),
          "encoding the training text should be shorter than its byte count")
