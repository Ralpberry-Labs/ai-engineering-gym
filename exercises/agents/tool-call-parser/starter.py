import json
import re


def parse_tool_calls(text):
    """Return (calls, errors). calls: [{"tool": str, "args": dict}, ...] in text order."""
    raise NotImplementedError
