The global norm is `sqrt` of the sum of every tensor's sum of squares, not the sum of per-tensor norms.
---
Compute one factor, `scale = min(1.0, max_norm / (total + eps))`, and multiply every gradient by it. The `min` stops small gradients from being scaled up; `eps` avoids dividing by zero.
---
For the schedule, handle the three ranges in order: `step < warmup_steps`, then `step >= total_steps`, then the cosine part. The cosine progress counts from the end of warmup: `(step - warmup_steps) / (total_steps - warmup_steps)`.
