"""Learner state: passes, attempts, hints used, XP, streaks and spaced review."""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

HOME = Path(os.environ.get("AIGYM_HOME", Path.home() / ".aigym"))
WORK = Path(os.environ.get("AIGYM_WORK", Path.home() / "aigym-work"))
REVIEW_DAYS = [1, 3, 7, 16, 35, 80]  # gaps between "rebuild it from blank" reviews

LEVELS = ["Tensor Tourist", "Gradient Apprentice", "Backprop Builder", "Loss Whisperer",
          "Attention Architect", "Model Mechanic", "Inference Engineer",
          "Agent Wrangler", "Alignment Adept", "Frontier Engineer"]


def today():
    return dt.date.fromisoformat(os.environ["AIGYM_TODAY"]) if os.environ.get("AIGYM_TODAY") \
        else dt.date.today()


class Progress:
    def __init__(self, path: Path | None = None):
        self.path = path or HOME / "progress.json"
        self.data = {"exercises": {}, "days": [], "current": None, "interview": None}
        if self.path.exists():
            try:
                self.data.update(json.loads(self.path.read_text()))
            except json.JSONDecodeError:
                pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True))
        tmp.replace(self.path)

    def ex(self, ex_id):
        return self.data["exercises"].setdefault(
            ex_id, {"attempts": 0, "passed": False, "hints": 0, "reviews": 0})

    def passed(self, ex_id):
        return self.data["exercises"].get(ex_id, {}).get("passed", False)

    def touch_day(self):
        d = today().isoformat()
        if d not in self.data["days"]:
            self.data["days"].append(d)

    def record(self, ex_id, ok, ms=None):
        """Record one check run. Returns 'first' on a first pass, 'review' on a
        review pass, else None."""
        e = self.ex(ex_id)
        e["attempts"] += 1
        self.touch_day()
        event = None
        if ok:
            t = today()
            if not e["passed"]:
                e["passed"], e["first_pass"] = True, t.isoformat()
                e["level"] = 0
                event = "first"
            elif e.get("in_review"):
                e["level"] = min(e.get("level", 0) + 1, len(REVIEW_DAYS) - 1)
                e["reviews"] = e.get("reviews", 0) + 1
                e["in_review"] = False
                event = "review"
            e["last_pass"] = t.isoformat()
            e["due"] = (t + dt.timedelta(days=REVIEW_DAYS[e.get("level", 0)])).isoformat()
            if ms is not None:
                e["best_ms"] = min(ms, e.get("best_ms", ms))
        elif e.get("in_review"):
            e["level"] = 0
        return event

    def due(self, exercises):
        t = today().isoformat()
        out = []
        for ex in exercises:
            e = self.data["exercises"].get(ex.id)
            if e and e.get("passed") and e.get("due", "9999") <= t:
                out.append(ex)
        return out

    def xp(self, exercises):
        total = 0
        for ex in exercises:
            e = self.data["exercises"].get(ex.id)
            if e and e.get("passed"):
                # hints cost a little XP; reviews earn a little more
                total += max(ex.xp - 2 * e.get("hints", 0), ex.xp // 2)
                total += 5 * e.get("reviews", 0)
        return total

    @staticmethod
    def level(xp):
        n = int((xp / 40) ** 0.5)
        n = min(n, len(LEVELS) - 1)
        lo, hi = 40 * n * n, 40 * (n + 1) ** 2
        return n + 1, LEVELS[n], lo, hi

    def streak(self):
        days = sorted({dt.date.fromisoformat(d) for d in self.data["days"]})
        if not days:
            return 0, 0
        best = cur = 1
        for a, b in zip(days, days[1:]):
            cur = cur + 1 if (b - a).days == 1 else 1
            best = max(best, cur)
        current = 0
        d = today()
        if days[-1] < d - dt.timedelta(days=1):
            return 0, best
        s = set(days)
        d = days[-1]
        while d in s:
            current += 1
            d -= dt.timedelta(days=1)
        return current, best


def work_file(ex):
    return WORK / ex.track / f"{ex.id}.py"
