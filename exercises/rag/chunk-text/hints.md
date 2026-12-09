Work on a list of words, not on characters: `text.split()` with no argument already splits on any whitespace and drops empty strings.
---
The window moves forward by `step = size - overlap` words each time. Slicing past the end of a list is safe in Python, so `words[start:start + size]` just gets shorter at the end.
---
A `for start in range(0, len(words), step)` loop emits one chunk too many: once `start + size >= len(words)` the chunk you just added already holds the last word, so break there.
