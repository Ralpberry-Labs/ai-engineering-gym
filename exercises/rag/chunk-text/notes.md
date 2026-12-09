## Why this matters

- **Chunking decides what your retriever can find.** Too big and the embedding blurs several topics together; too small and the chunk loses the context that makes it answerable. Most RAG quality bugs trace back here.
- **Overlap** protects facts that straddle a boundary. 10 to 20 percent of the chunk size is a common default.
- **Production chunkers count tokens, not words**, because the embedding model and the LLM context are limited in tokens. The sliding-window logic is identical; you just split with the tokenizer instead of `str.split`.

## Going further

- Recursive splitters (LangChain's `RecursiveCharacterTextSplitter`) try paragraph, then sentence, then word boundaries before falling back to a hard cut.
- Semantic chunking places boundaries where the embedding of consecutive sentences changes the most.
- Keep the chunk's start offset as metadata: you'll need it to cite sources and to reorder chunks in the context-packing exercise.
