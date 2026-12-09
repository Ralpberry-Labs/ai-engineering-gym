"""Tiny terminal styling helpers (no dependencies)."""
from __future__ import annotations

import os
import re
import shutil
import sys

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code):
    return lambda s: f"\033[{code}m{s}\033[0m" if COLOR else str(s)


bold, dim, red, green, yellow, blue, magenta, cyan = (
    _c("1"), _c("2"), _c("31"), _c("32"), _c("33"), _c("34"), _c("35"), _c("36"))

OK, BAD, TODO, ERR = green("✔"), red("✘"), yellow("○"), magenta("!")
ICON = {"pass": OK, "fail": BAD, "todo": TODO, "error": ERR}


def width():
    return min(shutil.get_terminal_size((88, 20)).columns, 100)


def bar(frac, n=24, fill="█", empty="░"):
    k = int(round(max(0.0, min(1.0, frac)) * n))
    return green(fill * k) + dim(empty * (n - k))


def rule(title=""):
    w = width()
    if not title:
        return dim("─" * w)
    t = f" {title} "
    return dim("──") + bold(t) + dim("─" * max(0, w - len(t) - 2))


def md(text):
    """Render a little Markdown for the terminal."""
    out, in_code = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            out.append("    " + cyan(line))
            continue
        if line.startswith("#"):
            out.append(bold(line.lstrip("# ").upper() if line.startswith("# ") else line.lstrip("# ")))
            continue
        line = re.sub(r"\*\*(.+?)\*\*", lambda m: bold(m.group(1)), line)
        line = re.sub(r"`([^`]+)`", lambda m: cyan(m.group(1)), line)
        line = re.sub(r"\$\$?([^$]+)\$\$?", lambda m: yellow(m.group(1)), line)
        out.append(line)
    return "\n".join(out)
