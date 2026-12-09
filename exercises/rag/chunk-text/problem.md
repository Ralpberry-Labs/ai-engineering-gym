# Chunk text with overlap

A retriever can't index a 40-page PDF as one vector. It splits the text into
chunks first, and every RAG pipeline starts with this step. Chunks overlap a
little so a sentence cut at a boundary still appears whole in one of them.

You will write the classic fixed-size word chunker with a sliding window.

## Task

Write `chunk_text(text, size, overlap)` in `solution.py`.

- Split `text` into words on any whitespace (spaces, tabs, newlines, runs of them).
- Return a list of strings. Each chunk is at most `size` words joined by a single space.
- The first chunk starts at word 0. Each next chunk starts `size - overlap` words later,
  so consecutive chunks share exactly `overlap` words.
- Stop as soon as a chunk reaches the last word. Never emit a final chunk that only
  repeats words already in the previous chunk.
- Text with no words returns `[]`. Never return an empty chunk.
- Raise `ValueError` if `size < 1`, `overlap < 0` or `overlap >= size`.

## Example

```python
>>> chunk_text("a b c d e f g", size=3, overlap=1)
['a b c', 'c d e', 'e f g']
>>> chunk_text("a b c d e f", size=4, overlap=2)
['a b c d', 'c d e f']           # no third chunk 'e f': it adds nothing new
>>> chunk_text("one  two\nthree", size=5, overlap=0)
['one two three']
>>> chunk_text("   ", size=3, overlap=1)
[]
```

## Constraints

- Python stdlib only; no regex needed.
- Must handle tens of thousands of words quickly (no quadratic string building).
