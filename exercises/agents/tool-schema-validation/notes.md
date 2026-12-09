## Why this matters

- **Tool calls fail on arguments, not on tool choice.** In production agents most tool errors are a missing field, a string where a number belongs, or a made-up key. Validating before you execute keeps bad data out of your database and APIs.
- **The error text is a prompt.** `$.days: below minimum 1` is something the model can act on in the next turn. A Python traceback is not. Good error paths noticeably raise the rate at which a model repairs its own call.
- **Strict mode.** OpenAI's structured outputs and Anthropic's `strict` tools use constrained decoding to guarantee the schema. Even then you still validate: you may change providers, use a local model, or receive calls from an untrusted client over MCP.

## Going further

- Add `oneOf` / `anyOf`, `pattern`, `minLength`, `format: date-time` and `$ref`.
- Coerce safe cases (`"3"` -> `3`) and report what you coerced, instead of failing.
- The `jsonrpc-tool-server` exercise uses this kind of check to return `-32602 Invalid params`.
