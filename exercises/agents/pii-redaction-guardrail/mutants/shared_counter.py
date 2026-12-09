import re

# Order matters: keys and emails contain digits that would otherwise look like phones or cards.
_PATTERNS = [
    ("API_KEY", re.compile(r"(?<![\w-])(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{36}|AKIA[0-9A-Z]{16})(?![\w-])")),
    ("EMAIL", re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
    ("CARD", re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])")),
    ("PHONE", re.compile(r"(?<![\w+])\+?\(?\d[\d ().-]{7,}\d(?!\w)")),
]
_PLACEHOLDER = re.compile(r"\[(?:API_KEY|EMAIL|CARD|PHONE)_\d+\]")


def _digits(s):
    return [int(c) for c in s if c.isdigit()]


def _luhn_ok(s):
    total = 0
    for i, d in enumerate(reversed(_digits(s))):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact(text):
    """Return (redacted_text, {placeholder: original})."""
    mapping = {}
    for kind, pattern in _PATTERNS:
        seen = {}

        def replace(m):
            value = m.group(0)
            if kind == "CARD" and not _luhn_ok(value):
                return value
            if kind == "PHONE" and not 10 <= len(_digits(value)) <= 15:
                return value
            if value not in seen:
                seen[value] = f"[{kind}_{len(mapping) + 1}]"
                mapping[seen[value]] = value
            return seen[value]

        text = pattern.sub(replace, text)
    return text, mapping


def restore(text, mapping):
    """Put the original values back for every placeholder in mapping."""
    return _PLACEHOLDER.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)
