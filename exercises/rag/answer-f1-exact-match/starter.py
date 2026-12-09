def normalize_answer(s: str) -> str:
    """Lowercase, drop punctuation, drop the words a/an/the, collapse whitespace."""
    raise NotImplementedError


def exact_match(prediction: str, golds: list[str]) -> float:
    """1.0 if the normalized prediction equals any normalized gold, else 0.0."""
    raise NotImplementedError


def f1_score(prediction: str, golds: list[str]) -> float:
    """Best token-level F1 between the prediction and any gold answer."""
    raise NotImplementedError
