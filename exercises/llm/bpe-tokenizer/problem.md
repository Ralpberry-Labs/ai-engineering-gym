# Byte-level BPE tokenizer

An LLM never sees characters. It sees integer token ids from a tokenizer.
GPT-2, GPT-4 and Llama 3 all use **byte-level byte-pair encoding (BPE)**:

1. Start from the UTF-8 bytes of the text. Every byte is a token id in `0..255`, so any string can be encoded and nothing is ever "unknown".
2. Count every adjacent pair of ids. Merge the most frequent pair into a new id. Repeat.

Merge number `k` (counting from 0) creates token id `256 + k`.

## Task

Write three functions in `solution.py`:

- `train_bpe(text, num_merges)` returns a list of merges, each a tuple `(left_id, right_id)`.
  - Count all adjacent pairs in the current id sequence (overlapping pairs count: `aaa` holds `(a, a)` twice).
  - Pick the pair with the highest count. On a tie, pick the **smallest** pair, comparing tuples (`(97, 98) < (256, 97)`).
  - Stop early if the best pair occurs fewer than 2 times, or no pairs are left.
  - Replace the pair everywhere, scanning left to right without overlap: `a a a` becomes `[256, a]`.
- `encode(text, merges)` returns a list of ints: the UTF-8 bytes of `text` with every merge applied, in the order the merges were learned.
- `decode(ids, merges)` returns the string. Expand every id back into its bytes, join them, then decode as UTF-8 with `errors="replace"`.

## Example

```python
>>> merges = train_bpe("aaabdaaabac", 3)
>>> merges
[(97, 97), (97, 98), (256, 257)]
>>> encode("aaabdaaabac", merges)
[258, 100, 258, 97, 99]
>>> decode([258, 100], merges)
'aaabd'
```

Merge 2 is a tie: `(256, 97)` and `(97, 98)` both occur twice. The smaller pair, `(97, 98)`, wins.

## Constraints

- Python stdlib only (NumPy is allowed but not needed).
- Treat the whole text as one sequence. No regex pre-splitting.
- `decode(encode(t, merges), merges) == t` must hold for every string `t`.
- Empty text gives no merges and encodes to `[]`.
