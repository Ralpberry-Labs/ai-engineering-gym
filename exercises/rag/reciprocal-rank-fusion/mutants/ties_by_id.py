def rrf(rankings: list[list], k: int = 60) -> list[tuple]:
    """Fuse ranked lists of ids into one list of (id, score), best first."""
    scores = {}  # dicts keep insertion order = first appearance
    for ranking in rankings:
        seen = set()
        for rank, doc in enumerate(ranking, start=1):
            if doc in seen:
                continue
            seen.add(doc)
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    # sorted() is stable, so equal scores keep first-appearance order
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
