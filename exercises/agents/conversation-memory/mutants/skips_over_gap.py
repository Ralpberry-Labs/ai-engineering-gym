SUMMARY_PREFIX = "Summary of earlier conversation: "


def _units(msgs):
    """Group an assistant tool-call message with the tool results that follow it."""
    units, i = [], 0
    while i < len(msgs):
        j = i + 1
        if msgs[i].get("role") == "assistant" and msgs[i].get("tool_calls"):
            while j < len(msgs) and msgs[j].get("role") == "tool":
                j += 1
        units.append(msgs[i:j])
        i = j
    return units


def trim_history(messages, budget, count_tokens, summarize, summary_budget=200):
    """Return head + [summary] + newest units that fit, or a copy of messages if all fit."""
    if sum(count_tokens(m) for m in messages) <= budget:
        return list(messages)

    head = messages[:1] if messages and messages[0].get("role") == "system" else []
    rest = messages[len(head):]
    room = budget - sum(count_tokens(m) for m in head) - summary_budget

    kept, used = [], 0
    for unit in reversed(_units(rest)):
        cost = sum(count_tokens(m) for m in unit)
        if used + cost > room:
            continue
        kept[:0] = unit
        used += cost

    dropped = rest[:len(rest) - len(kept)]
    summary = {"role": "system", "content": SUMMARY_PREFIX + summarize(dropped)}
    return head + [summary] + kept
