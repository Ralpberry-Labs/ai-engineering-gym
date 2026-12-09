## Why this matters

- **Beam search is the standard decoder for tasks with one right answer**: machine translation (Marian, NLLB), speech recognition (Whisper uses beam size 5), summarization models like BART and T5, and constrained generation of structured output.
- **Retire finished hypotheses.** A beam that hit EOS is a complete answer. Expanding it further wastes compute and lets junk crowd out real candidates.
- **Length bias is real.** Without normalization, beam search prefers very short outputs, sometimes just EOS. Google's NMT paper used $\alpha$ around 0.6 to 0.7. Hugging Face exposes this as `length_penalty`.
- **Batching the model call** (one `step_fn` per step for all beams) is how it runs on a GPU: beams become rows of a batch, and their KV caches are reordered with an index gather every step.

## Going further

- Chat LLMs rarely use beam search: it produces bland, repetitive text for open-ended prompts. Sampling (previous exercise) wins there.
- Hugging Face keeps `2 * beam_size` candidates per step so that EOS candidates never shrink the beam. Try that variant and compare.
- Diverse beam search, constrained beam search (force certain words to appear) and best-first search over reasoning steps (tree-of-thought, process reward models) are all extensions of the same loop.
