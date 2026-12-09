## Why this matters

- **LLM calls are slow and expensive; embeddings are cheap.** For support bots and FAQ-style traffic, a semantic cache can serve a large share of requests in milliseconds. GPTCache, Redis LangCache and most AI gateways offer one.
- **The threshold is a precision/recall trade-off.** Too low and "How do I cancel my order?" returns the answer to "How do I place an order?". Teams tune it on logged query pairs labelled same/different.
- **Hit rate is the number to watch.** That's why your cache keeps counters: they go straight onto the dashboard.

## Going further

- Scope the cache: key by tenant, user permissions and model version so one user never sees another's answer and stale answers expire with the model.
- Add a TTL for answers that depend on fresh data.
- At large capacity, replace the linear scan with an approximate index like the IVF index you build next.
