Build the units first with a small helper: walk the list, and when you see an assistant message with `tool_calls`, extend the unit over every following `"tool"` message. Then the budget loop only ever deals with whole units.
---
Compute `room = budget - tokens(head) - summary_budget` up front. Walk `reversed(units)`, adding each unit's cost, and `break` (not `continue`) at the first one that doesn't fit, so the kept part has no gaps.
---
Everything between the head and the first kept message is the dropped part: `rest[:len(rest) - len(kept)]`. Summarise it once and put the summary right after the head.
