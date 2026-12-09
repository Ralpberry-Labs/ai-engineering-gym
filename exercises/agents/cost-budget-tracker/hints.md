Write `cost` first and make everything else call it. The cached tokens come out of the input count: `(input - cached) * p_in + cached * p_cached`. Get the cached price with `prices[model].get("cached_input", prices[model]["input"])`.
---
`check` compares `spent + estimate` against the budget with a strict `>`, and only reads `spent`. `record` adds to `spent` without checking anything.
---
Keep a dict of per-model running totals, created with `setdefault` on the first record. `report` can return copies of those dicts.
