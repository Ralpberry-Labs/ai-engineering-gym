## Why this matters

- **Every LLM bill is counted in tokens.** A tokenizer that compresses your language well makes prompts cheaper and leaves more room in the context window. Code, Hindi or Japanese often cost 2 to 4 times more tokens than English text of the same length, because the merges were learned mostly on English.
- **Byte-level means no unknown tokens.** Any string, including binary junk, maps to valid ids. That is why GPT-2 moved from characters to bytes.
- **Decode bugs are real bugs.** Streaming APIs emit one token at a time, and a token can end halfway through a UTF-8 character. Production streamers buffer incomplete bytes instead of printing them, which is the same lesson as your last check.
- **Tokenization explains odd model behaviour**: why models miscount letters in "strawberry", why leading spaces matter, why numbers are split oddly.

## Going further

- Real tokenizers first split text with a regex (words, numbers, punctuation, leading spaces) and only merge inside each piece. That stops merges like `"dog."` from crossing word boundaries.
- Training here is $O(\text{merges} \times n)$. Fast trainers (Hugging Face `tokenizers`, `tiktoken`'s trainer) update pair counts incrementally and keep a priority queue.
- Special tokens like `<|endoftext|>` are added outside the merge table and must never be produced by encoding user text, or a user can inject them.
- SentencePiece's unigram model is the main alternative: it starts from a big vocabulary and prunes, instead of growing one.
