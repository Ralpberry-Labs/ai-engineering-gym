## Why this matters

- **Exact match and F1 are the default answer metrics** for extractive QA and short-answer RAG (SQuAD, Natural Questions, TriviaQA, HotpotQA). Your numbers are only comparable to published ones if you normalize exactly like this.
- **Multiple golds are normal.** "JFK", "John F. Kennedy" and "President Kennedy" are all right. Taking the max is how benchmarks avoid punishing a correct paraphrase.
- **Normalization details move scores by several points.** That's why everybody copies the official SQuAD script instead of writing their own regex.

## Going further

- Token F1 fails for long, free-form answers. There, teams use LLM-as-judge grading or semantic similarity, and keep EM/F1 as a cheap sanity check.
- Answer containment (does the normalized gold appear inside the normalized prediction?) is a common third metric for chatty models that wrap the answer in a sentence.
