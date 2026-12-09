## Why this matters

- **Provider limits come in tokens, not only requests.** OpenAI and Anthropic enforce RPM, input TPM and output TPM per model. Production clients run one bucket per limit and admit a call only when every bucket allows it.
- **Client-side limiting beats retrying.** Each 429 costs a round trip and a backoff. A local bucket that knows its budget smooths the load and keeps latency predictable.
- **Injected clocks make time testable.** The same pattern (pass `clock`, never call `time.time()` inside) is how you test timeouts, caches with TTLs and schedulers without sleeping.

## Going further

- Use `time.monotonic()` in production: it never goes backwards.
- For several processes, keep the bucket in Redis and update it atomically with a Lua script.
- When you don't know the true cost up front (output tokens), reserve an estimate and settle the difference after the call. The `cost-budget-tracker` exercise uses the same idea for money.
