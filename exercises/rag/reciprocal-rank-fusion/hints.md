Keep one dict from id to running score. Loop over each ranking with `enumerate(ranking, start=1)` so the top result gets rank 1.
---
Python dicts remember insertion order, and `sorted` is stable. If you insert ids the first time you meet them and sort only by `-score`, ties come out in first-appearance order with no extra work. Don't add the id itself to the sort key.
---
Track a `seen` set per ranking to skip repeats of the same id inside that one list.
