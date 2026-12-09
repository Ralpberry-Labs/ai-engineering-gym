# Near-duplicate detection with shingles and MinHash

Scraped corpora are full of near-copies: the same article on five mirror
sites, a page with a different footer, a doc saved as v1 and v2. Duplicates
waste index space, skew retrieval toward repeated text and leak test data into
training sets. Every serious data pipeline deduplicates them first.

The standard recipe:

- Turn each document into a set of **shingles**: every run of $n$ consecutive words.
- Two documents are near-duplicates if the **Jaccard similarity** of their shingle sets is high:
  $J(A, B) = |A \cap B| \,/\, |A \cup B|$.
- At scale, compare short **MinHash signatures** instead of full sets. For a random hash
  function $h$, $P[\min h(A) = \min h(B)] = J(A, B)$, so the fraction of matching
  signature positions estimates $J$.

## Task

Write four functions in `solution.py`.

**`shingles(text, n=3)`** returns a `set` of strings.
Lowercase the text and split it on whitespace. Each shingle is `n` consecutive words joined by
one space. If there are fewer than `n` words (but at least one), return a set with one shingle:
all the words joined. No words returns an empty set.

**`jaccard(a, b)`** returns a float for two sets. Two empty sets have Jaccard `1.0`.

**`minhash_signature(shingle_set, num_perm=128, seed=0)`** returns an `int64` NumPy array of
shape `(num_perm,)`. Use exactly this hash family, so results are reproducible:

```python
P = 2**31 - 1                                   # a prime
rng = np.random.default_rng(seed)
a = rng.integers(1, P, size=num_perm)           # draw a first,
b = rng.integers(0, P, size=num_perm)           # then b
h = zlib.crc32(shingle.encode("utf-8")) % P     # base hash of one shingle
# hash j of that shingle: (a[j] * h + b[j]) % P
```

Position `j` of the signature is the minimum of hash `j` over all shingles in the set.
An empty set gives a signature filled with `P`.

**`dedupe(docs, threshold=0.8, n=3)`** returns a sorted list of the indices of the documents to keep.
Walk the documents in order. Keep a document unless the Jaccard of its shingles with some
**already kept** document is `>= threshold`. Compare with exact Jaccard, not MinHash.

## Example

```python
>>> sorted(shingles("The cat sat on the mat", n=3))
['cat sat on', 'on the mat', 'sat on the', 'the cat sat']
>>> jaccard({"x", "y"}, {"y", "z"})
0.3333333333333333
>>> a = minhash_signature(shingles("the quick brown fox jumps over the lazy dog"), num_perm=256)
>>> a.shape, a.dtype
((256,), dtype('int64'))
>>> dedupe(["red green blue", "red green blue", "cyan magenta yellow"], threshold=0.8, n=1)
[0, 2]
```

## Constraints

- Python stdlib (`zlib`) + NumPy. Don't use Python's built-in `hash()` for strings:
  it is randomized per process, so signatures would change between runs.
- Vectorize the signature over the `num_perm` hash functions; `a * h` fits in `int64`.
