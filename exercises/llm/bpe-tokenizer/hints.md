`collections.Counter(zip(ids, ids[1:]))` counts every adjacent pair in one line.
---
For the tie-break, sort by a key that puts the highest count first and then the smallest pair: `min(counts, key=lambda p: (-counts[p], p))`.
---
The merge loop needs an index you move by hand: when `ids[i], ids[i+1]` is the pair, append the new id and jump `i += 2`; otherwise append `ids[i]` and move `i += 1`.
---
For `decode`, build a table from id to `bytes`: ids below 256 are `bytes([i])`, and merge `k` is `table[a] + table[b]`. Join all the bytes first and decode once at the end. A single emoji spans 4 bytes, which can land in different tokens.
