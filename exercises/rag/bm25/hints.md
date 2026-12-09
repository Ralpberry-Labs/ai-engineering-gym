In `__init__`, build one `collections.Counter` per document (term frequencies), the document lengths, avgdl, and a document-frequency Counter. For df, update it with `counts.keys()` so a term that appears 5 times in one document still counts as 1 document.
---
The length part `k1 * (1 - b + b * |D| / avgdl)` doesn't depend on the query. Compute it once as an array over all documents.
---
In `scores`, loop over the query terms and add `idf * f * (k1 + 1) / (f + norm)` as a vector over all documents, where `f` is that term's count in each document. Skip terms with no idf (they appear nowhere).
