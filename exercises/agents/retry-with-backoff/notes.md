## Why this matters

- **Every production LLM client does this.** The OpenAI and Anthropic SDKs retry 408/409/429/5xx with exponential backoff and jitter, and honour `retry-after` headers. When you call through a gateway or your own tool APIs, you write it yourself.
- **Jitter prevents retry storms.** Without it, clients that failed together retry together, and the overloaded service gets hit by synchronised waves. AWS's "Exponential Backoff and Jitter" analysis shows full jitter cuts total work and completion time.
- **Not everything should be retried.** A 400 "invalid request" will fail forever. Retrying it wastes time and money, so you filter by error type.

## Going further

- Add a total deadline: stop retrying when the next sleep would pass it.
- Retries multiply load during an outage. Pair them with a circuit breaker and a client-side rate limiter (next exercise).
- Only retry side-effecting tools when they are idempotent, or send an idempotency key so the server can drop duplicates.
