## Why this matters

- **Runaway agents are a billing incident.** A loop that retries a 100k-token prompt a few hundred times costs real money in minutes. A per-task budget checked before each call is the simplest effective guard.
- **Cached tokens change the math.** With prompt caching, a long system prompt or document can cost about a tenth as much on repeat calls. Trackers that ignore the cached split overestimate cost and throttle a healthy agent.
- **Record after, check before.** The estimate is only a guess (output length is unknown), so the real usage from the API response is what you add up. Provider dashboards lag by hours; your tracker is the live number.

## Going further

- Estimate output tokens as `max_tokens` for a strict bound, or from history for a looser one.
- Track cache *writes* too: some providers charge extra for writing to the cache.
- Use `decimal.Decimal` or integer micro-dollars when the totals feed invoices.
- Feed the per-model report into routing: send easy steps to the cheaper model when the budget is tight.
