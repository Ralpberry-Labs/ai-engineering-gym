## Why this matters

- **Text tool calling is everywhere.** Local models, older fine-tunes, ReAct prompts and "JSON mode" fallbacks all produce calls as text. Every agent framework ships a parser like this one, and most agent bugs in the wild start with a parser that was too strict or too loose.
- **Never eval model output.** `ast.literal_eval` looks safe and accepts single quotes, but the point of a parser is to define exactly what the model may send. `eval` on model text is a remote-code-execution hole, and prompt injection makes it reachable.
- **Errors are feedback.** Returning `invalid JSON in block 1: Expecting ',' delimiter` lets the agent loop ask the model to fix its output instead of silently dropping the call.

## Going further

- Native tool calling (OpenAI `tool_calls`, Anthropic `tool_use` blocks) moves this into the API, but you still parse streamed argument fragments and handle truncated JSON at `max_tokens`.
- Grammar-constrained decoding (llama.cpp GBNF, Outlines, XGrammar) makes malformed calls impossible by masking invalid tokens during sampling.
- Repair strategies: close unbalanced braces for truncated output, or re-prompt with the error text.
