# Conversation memory under a token budget

An agent's history grows every turn, but the context window doesn't. Before each model call you trim the history
to a token budget. The usual policy: keep the system prompt, keep the most recent turns, and replace everything
older with one short summary.

There is one hard rule. In the chat APIs, an assistant message that requests tools (it has `"tool_calls"`) must be
followed by the `"tool"` messages with the results. Drop one without the other and the API rejects the request.
They are kept or dropped together.

## Task

Write `trim_history(messages, budget, count_tokens, summarize, summary_budget=200)`.

- `messages`: a list of dicts with `"role"` (`"system"`, `"user"`, `"assistant"` or `"tool"`) and `"content"` (a `str`).
  Assistant messages may also have `"tool_calls"`.
- `count_tokens(msg)` returns the token count of one message. `summarize(msgs)` returns a short `str` summary of a list of messages.
- `summary_budget`: tokens reserved for the summary message.

Rules:

1. If the total tokens of all messages is `<= budget`, return a new list with the same messages. Do not call `summarize`.
2. Otherwise, the **head** is the first message if its role is `"system"` (else nothing). It is always kept.
3. Split the remaining messages into **units**. An assistant message with non-empty `"tool_calls"` plus all the `"tool"`
   messages right after it form one unit. Every other message is a unit on its own.
4. The room for kept units is `budget - tokens(head) - summary_budget`. Walk the units from newest to oldest and keep each one
   while the running total stays `<= room`. Stop at the first unit that doesn't fit: the kept part is one unbroken block of the newest units.
5. Call `summarize` exactly once with the list of dropped messages, oldest first. Build
   `{"role": "system", "content": "Summary of earlier conversation: " + summary}`.
6. Return `head + [summary message] + kept messages`.

Return the original message dicts (not copies), and do not modify `messages`.

## Example

```python
count = lambda m: 1 + len(m["content"].split())
msgs = [{"role": "system", "content": "You are a travel agent."},          # 6 tokens
        {"role": "user", "content": "Find me a flight to Lisbon."},        # 7
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},  # 1
        {"role": "tool", "content": "TP123 at 09:10, 240 EUR"},            # 6
        {"role": "assistant", "content": "TP123 leaves at 09:10."},        # 5
        {"role": "user", "content": "Book it."}]                           # 3
out = trim_history(msgs, budget=25, count_tokens=count,
                   summarize=lambda d: f"user asked for {len(d)} things", summary_budget=6)
# room = 25 - 6 - 6 = 13: keep "Book it." (3), "TP123 leaves..." (5); the tool unit (7) doesn't fit.
[m["content"] for m in out]
# ['You are a travel agent.', 'Summary of earlier conversation: user asked for 3 things',
#  'TP123 leaves at 09:10.', 'Book it.']
```

## Constraints

- Standard library only.
- If even the newest unit does not fit, keep no units: return the head and the summary.
