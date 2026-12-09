## Why this matters

- **Vector databases** usually store unit-normalized embeddings, so cosine similarity becomes a plain dot product and maximum inner product search works directly.
- **CLIP and other contrastive models** compute a `(batch, batch)` cosine matrix between image and text embeddings, divide it by a temperature, and apply cross-entropy along each row.
- **Zero vectors happen**: an empty document, a padded position, a dead feature. `F.normalize` in PyTorch clamps the norm with an `eps` for exactly this reason. One `nan` row can wreck a whole training step.

## Going further

- Add a temperature and turn each row into a softmax over candidates. That is the InfoNCE loss.
- Store normalized embeddings in float16 or int8 and measure how much the ranking changes.
- With unit vectors, `||a - b||^2 = 2 - 2 cos(a, b)`, so Euclidean and cosine nearest neighbours agree.
