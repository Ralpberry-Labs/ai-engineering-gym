## Why this matters

- **Quantization is how big models fit on real hardware.** LLM.int8(), SmoothQuant, GPTQ, AWQ and llama.cpp's GGUF formats all build on the scale-and-round step you wrote. Serving stacks (TensorRT-LLM, vLLM) ship W8A8 kernels just like `int8_matmul`.
- **Outliers drive the design.** Dettmers et al. found that above about 6.7B parameters a few feature dimensions carry huge values. Per-tensor scales then destroy accuracy. Per-channel weight scales and per-token activation scales are the standard fix; SmoothQuant moves outliers from activations into weights first.
- **Accumulator width is a hardware fact.** GPU int8 tensor cores (DP4A, IMMA) multiply int8 and accumulate into int32. Forgetting that in a reference implementation gives silently wrapped numbers.
- **Measure error, don't assume it.** Your checks bounded the per-weight error by $s/2$ and the matmul error by a relative norm. Real pipelines track perplexity before and after quantization.

## Going further

- 4-bit formats (GPTQ, AWQ, NF4 in QLoRA) use **group-wise** scales: one scale per 64 or 128 input values, a middle ground between per-channel and per-element.
- Asymmetric quantization adds a zero point so ranges like `[0, 6]` use all 256 levels; it matters for activations after ReLU.
- FP8 (E4M3) is replacing int8 on newer GPUs (H100 and later) for both training and inference, but the scaling logic is the same.
