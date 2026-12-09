def pack_context(chunks: list[str], scores, budget: int, count_tokens) -> list[int]:
    """Indices of the chunks to put in the prompt, in document order."""
    raise NotImplementedError
