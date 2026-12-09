from aigym.harness import check, close, raises


def _eq(got, want, what):
    check(got == want, f"{what}: got {got!r}, want {want!r}")


def test_normalize_basic(m):
    """lowercases, drops punctuation and articles, collapses spaces"""
    _eq(m.normalize_answer("The  Eiffel Tower!"), "eiffel tower", "normalize('The  Eiffel Tower!')")
    _eq(m.normalize_answer("  An apple,\ta day. "), "apple day", "normalize('  An apple,\\ta day. ')")


def test_normalize_punctuation_deleted(m):
    """punctuation is deleted, not turned into a space"""
    _eq(m.normalize_answer("Don't stop"), "dont stop", "normalize(\"Don't stop\")")
    _eq(m.normalize_answer("U.S.A."), "usa", "normalize('U.S.A.')")
    _eq(m.normalize_answer("3,000-km"), "3000km", "normalize('3,000-km')")


def test_normalize_whole_word_articles(m):
    """only whole words a/an/the are removed"""
    _eq(m.normalize_answer("A banana and the theory"), "banana and theory",
        "normalize('A banana and the theory')")
    _eq(m.normalize_answer("anthem of an atheist"), "anthem of atheist", "normalize('anthem of an atheist')")


def test_exact_match(m):
    """exact match after normalization, against any gold"""
    _eq(m.exact_match("eiffel tower", ["The Eiffel Tower", "Tour Eiffel"]), 1.0, "exact_match hit on gold 1")
    _eq(m.exact_match("Tour  eiffel.", ["The Eiffel Tower", "Tour Eiffel"]), 1.0, "exact_match hit on gold 2")
    _eq(m.exact_match("Eiffel", ["The Eiffel Tower"]), 0.0, "exact_match partial answer")
    raises(ValueError, m.exact_match, "x", [], msg="exact_match with no golds must raise ValueError")


def test_f1_partial(m):
    """token F1 for a long prediction"""
    close(m.f1_score("the tall Eiffel tower in Paris", ["Eiffel Tower"]), 2 * 0.4 * 1.0 / 1.4,
          what="f1('the tall Eiffel tower in Paris', ['Eiffel Tower'])")
    close(m.f1_score("Barack Obama", ["Obama"]), 2 / 3, what="f1('Barack Obama', ['Obama'])")


def test_f1_max_over_golds(m):
    """F1 is the best score over the gold answers, not the average"""
    close(m.f1_score("Paris", ["London", "Paris, France"]), 2 / 3,
          what="f1('Paris', ['London', 'Paris, France'])")
    close(m.f1_score("in 1969", ["1969", "July 1969", "the summer of 1969"]), 2 / 3,
          what="f1('in 1969', three golds)")


def test_f1_duplicate_tokens(m):
    """shared tokens are counted with multiplicity"""
    close(m.f1_score("new new york", ["new york"]), 2 * (2 / 3) * 1.0 / (2 / 3 + 1.0),
          what="f1('new new york', ['new york'])")
    close(m.f1_score("very very good", ["very good very good"]), 2 * 1.0 * 0.75 / 1.75,
          what="f1('very very good', ['very good very good'])")


def test_f1_empty_cases(m):
    """empty after normalization: 1.0 only if both sides are empty"""
    close(m.f1_score("The", ["a"]), 1.0, what="f1('The', ['a']) (both normalize to empty)")
    close(m.f1_score("", ["Paris"]), 0.0, what="f1('', ['Paris'])")
    close(m.f1_score("Paris", ["!!"]), 0.0, what="f1('Paris', ['!!'])")
    raises(ValueError, m.f1_score, "x", [], msg="f1_score with no golds must raise ValueError")
