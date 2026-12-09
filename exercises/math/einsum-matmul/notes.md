## Why this matters

- **Attention** is two einsums: `"bhtd,bhsd->bhts"` for scores and `"bhts,bhsd->bhtd"` to mix values. Reading model code in PyTorch, JAX and NumPy means reading strings like these.
- **Mixture-of-experts, multi-query and grouped-query attention** are written with einsum because the shapes get awkward with plain `@`.
- **The bilinear form** $x^\top W y$ appears in bilinear attention, knowledge-graph scoring (RESCAL, DistMult) and in many reward and ranking heads.
- **The trace trick** shows up in Hutchinson-style estimators of a Hessian trace, used in second-order optimizers and model compression.

## Going further

- Pass `optimize=True` (or use `np.einsum_path`) on a 3-operand contraction and see the order NumPy chooses. The order can change the cost by orders of magnitude.
- Write the value step `"bhts,bhsd->bhtd"` and a softmax between the two to get a full attention layer.
- Libraries like `einops` add `rearrange` and `reduce` built on the same naming idea.
