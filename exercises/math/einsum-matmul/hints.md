Name every input axis with a letter. Keep a letter in the output if that axis survives; drop it if it is summed away. The batch letter `b` should appear in every operand and in the output.
---
A repeated letter inside one operand reads the diagonal: `"ii->"` is the trace of a matrix. Add the batch letter in front for a batch of matrices.
---
For attention, queries and keys share `b`, `h` and the feature axis `d`. Sum over `d`, and put the query position before the key position in the output: `"bhtd,bhsd->bhts"`.
