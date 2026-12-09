import copy
from aigym.harness import check


def count(msg):
    return 1 + len(msg["content"].split())


def msg(role, tokens, tag, **extra):
    """A message that costs exactly `tokens` under count()."""
    words = [tag] + ["w"] * (tokens - 2) if tokens >= 2 else []
    return dict(role=role, content=" ".join(words), **extra)


class Summarizer:
    def __init__(self):
        self.calls = []

    def __call__(self, dropped):
        self.calls.append(list(dropped))
        return f"{len(dropped)} earlier messages"


def _tags(out):
    return [x["content"].split()[0] if x["content"] else "<tool_calls>" for x in out]


def _eq(got, want, what):
    check(got == want, f"{what}:\n  got : {got}\n  want: {want}")


def _chat(n, size=10):
    return [msg("system", 10, "sys")] + [msg("user" if i % 2 else "assistant", size, f"m{i}") for i in range(1, n + 1)]


def test_fits_unchanged(m):
    """a history within budget comes back unchanged, with no summary"""
    msgs, s = _chat(4), Summarizer()
    out = m.trim_history(msgs, 50, count, s, summary_budget=5)
    _eq(_tags(out), _tags(msgs), "messages")
    check(out is not msgs, "return a new list, not the caller's list")
    check(s.calls == [], "summarize must not be called when everything fits")


def test_basic_trim(m):
    """keeps the system prompt, a summary, and the newest messages that fit"""
    msgs, s = _chat(6), Summarizer()
    out = m.trim_history(msgs, 55, count, s, summary_budget=4)
    _eq(_tags(out), ["sys", "Summary", "m3", "m4", "m5", "m6"], "kept messages")
    _eq(out[1], {"role": "system", "content": "Summary of earlier conversation: 2 earlier messages"}, "summary message")
    check(len(s.calls) == 1, f"summarize must be called exactly once, got {len(s.calls)}")
    _eq(_tags(s.calls[0]), ["m1", "m2"], "messages passed to summarize")


def test_tool_results_stay_with_their_call(m):
    """an assistant tool call and its tool results are kept or dropped together"""
    msgs = [msg("system", 5, "sys"), msg("user", 10, "u1"),
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a"}, {"id": "b"}]},
            msg("tool", 10, "r1", tool_call_id="a"), msg("tool", 10, "r2", tool_call_id="b"),
            msg("assistant", 10, "a2"), msg("user", 10, "u3")]
    s = Summarizer()
    out = m.trim_history(msgs, 40, count, s, summary_budget=5)
    _eq(_tags(out), ["sys", "Summary", "a2", "u3"], "kept messages")
    for i, x in enumerate(out):
        if x["role"] == "tool":
            check(out[i - 1]["role"] == "tool" or out[i - 1].get("tool_calls"),
                  f"message {i} is a tool result whose tool call was dropped")
    _eq(_tags(s.calls[0]), ["u1", "<tool_calls>", "r1", "r2"], "messages passed to summarize")


def test_keeps_an_unbroken_suffix(m):
    """stops at the first unit that doesn't fit; never skips over it to older ones"""
    msgs = [msg("system", 5, "sys"), msg("user", 10, "u1"), msg("assistant", 10, "a2"),
            msg("user", 5, "u3"), msg("assistant", 40, "a4"), msg("user", 5, "u5")]
    out = m.trim_history(msgs, 40, count, Summarizer(), summary_budget=5)
    _eq(_tags(out), ["sys", "Summary", "u5"], "kept messages")


def test_reserves_room_for_summary(m):
    """kept messages leave summary_budget tokens free"""
    msgs, s = _chat(6), Summarizer()
    out = m.trim_history(msgs, 50, count, s, summary_budget=20)
    _eq(_tags(out), ["sys", "Summary", "m5", "m6"], "kept messages")
    kept = sum(count(x) for x in out if x is not out[1])
    check(kept + 20 <= 50, f"system + kept messages use {kept} tokens, leaving less than 20 for the summary")


def test_no_system_prompt(m):
    """without a system prompt the summary comes first"""
    msgs = [msg("user" if i % 2 else "assistant", 10, f"m{i}") for i in range(1, 6)]
    out = m.trim_history(msgs, 30, count, Summarizer(), summary_budget=5)
    _eq(_tags(out), ["Summary", "m4", "m5"], "kept messages")
    check(out[0]["role"] == "system", "the summary message has role 'system'")


def test_nothing_fits(m):
    """if even the newest message is too big, return head + summary"""
    msgs, s = [msg("system", 5, "sys"), msg("user", 10, "u1"), msg("user", 60, "u2")], Summarizer()
    out = m.trim_history(msgs, 40, count, s, summary_budget=5)
    _eq(_tags(out), ["sys", "Summary"], "kept messages")
    _eq(_tags(s.calls[0]), ["u1", "u2"], "messages passed to summarize")


def test_input_untouched(m):
    """returns the original message objects and does not modify the input"""
    msgs = _chat(6)
    before = copy.deepcopy(msgs)
    out = m.trim_history(msgs, 55, count, Summarizer(), summary_budget=4)
    check(msgs == before, "trim_history modified the caller's messages")
    check(out[-1] is msgs[-1] and out[0] is msgs[0], "return the original message dicts, not copies")
