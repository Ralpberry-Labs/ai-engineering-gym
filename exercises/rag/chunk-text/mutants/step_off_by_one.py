def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of at most `size` words; neighbours share `overlap` words."""
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap + 1
    chunks = []
    start = 0
    while True:
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):  # this chunk reached the end
            break
        start += step
    return chunks
