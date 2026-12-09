Handle one query at a time: count its relevant docs `R` (grades above 0), skip it if `R == 0`, cut the ranking to `docs[:k]`, then look up each id's grade with `rel.get(doc, 0)`.
---
Write one small `dcg(grades)` helper: `sum((2**g - 1) / log2(i + 2) for i, g in enumerate(grades))`. With 0-based `i`, rank 1 is divided by `log2(2) = 1`. Use it for both DCG and IDCG.
---
IDCG comes from the labels, not from what was retrieved: `sorted(rel.values(), reverse=True)[:k]`. Then average each metric over only the queries you didn't skip.
