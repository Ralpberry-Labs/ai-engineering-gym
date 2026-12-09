SUMMARY_PREFIX = "Summary of earlier conversation: "


def trim_history(messages, budget, count_tokens, summarize, summary_budget=200):
    """Return head + [summary] + newest units that fit, or a copy of messages if all fit."""
    raise NotImplementedError
