## Why this matters

- **Convolution becomes GEMM.** cuDNN and most CPU libraries lower convolutions to matrix multiplies (im2col or implicit-GEMM variants), because matmul units are where the hardware's speed is. Your version does the same thing: one `@` does all the arithmetic.
- **The memory cost is real.** im2col copies every input pixel up to `KH * KW` times. That trade (more memory for a fast matmul) is why newer kernels do the gathering on the fly ("implicit GEMM") instead of building the full matrix.
- **Deep learning "convolution" is cross-correlation.** The kernel is never flipped. Since the weights are learned, it makes no difference to the model, but it matters when you port weights or compare with `scipy.signal.convolve2d`.
- The same patching trick turns an image into tokens in Vision Transformers: a stride-16, 16x16 conv is exactly ViT's patch embedding.

## Going further

- Write the backward pass: `dW` comes from `cols` and `dout` with one matmul; `dx` needs **col2im**, which scatters and *adds* patch gradients back (overlapping patches sum).
- Add dilation (spaced-out kernel taps) and groups (depthwise convolution, as in MobileNet).
- Compare speed with the naive loops on a 32x32 image with 64 channels.
