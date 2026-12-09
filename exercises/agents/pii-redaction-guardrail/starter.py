import re


def redact(text):
    """Return (redacted_text, {placeholder: original})."""
    raise NotImplementedError


def restore(text, mapping):
    """Put the original values back for every placeholder in mapping."""
    raise NotImplementedError
