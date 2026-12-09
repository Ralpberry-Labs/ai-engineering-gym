Shingles: `words = text.lower().split()`, then `{" ".join(words[i:i+n]) for i in range(len(words) - n + 1)}`. Handle "no words" and "fewer than n words" before that line.
---
Jaccard is `len(a & b) / len(a | b)`. The union is not `len(a) + len(b)`: shared items would be counted twice. Check for an empty union first.
---
MinHash: build all base hashes `h` as an int64 array, then the full table `(a[:, None] * h[None, :] + b[:, None]) % P` with shape `(num_perm, num_shingles)`, and take `.min(axis=1)`. Use `min`, not `max`, to match the spec.
---
In `dedupe`, keep a list of the shingle sets of the documents you kept and compare each new document only against those. A dropped document must not cause later ones to be dropped.
