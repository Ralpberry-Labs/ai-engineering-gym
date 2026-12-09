## Why this matters

- **LoRA is how most fine-tuning is done today.** Hugging Face PEFT, Axolotl, Unsloth and the fine-tuning APIs of most providers use it or its variants. QLoRA puts it on top of a 4-bit base model, so a 65B model fits on one 48 GB GPU.
- **Zero-init B is not a detail.** It guarantees training starts from the exact base model, so early steps cannot wreck what the model already knows.
- **`alpha / r` decouples rank and step size.** You can try $r = 8$ and $r = 64$ without retuning the learning rate.
- **Merge for latency, unmerge for flexibility.** A merged adapter has zero inference overhead. Unmerged adapters let one server hold one base model and hundreds of customer adapters (S-LoRA, vLLM multi-LoRA, Punica), choosing one per request.
- **Never mutate the shared base.** In a multi-adapter server, an in-place merge on a shared weight changes the model for every other tenant.

## Going further

- Merging is exact only in float64. Merging into bf16 or a quantized base loses precision, which is why QLoRA adapters are usually served unmerged or merged into a dequantized copy.
- DoRA splits the weight into magnitude and direction and adapts both; rsLoRA uses $\alpha / \sqrt{r}$ for better scaling at high rank.
- In training, only `A` and `B` get gradients and optimizer state, which is where most of the memory saving comes from (Adam keeps two extra numbers per trainable parameter).
