"""Find and load exercises and tracks."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("AIGYM_EXERCISES", PKG.parent / "exercises"))
if not ROOT.exists():  # installed as a package: exercises ship inside it
    ROOT = PKG / "exercises"

DIFFICULTY = {"easy": 1, "medium": 2, "hard": 3}
XP = {"easy": 10, "medium": 25, "hard": 50}


@dataclass
class Exercise:
    path: Path
    meta: dict
    track: str = ""
    order: int = 0

    @property
    def id(self):
        return self.meta["id"]

    @property
    def title(self):
        return self.meta["title"]

    @property
    def difficulty(self):
        return self.meta.get("difficulty", "medium")

    @property
    def xp(self):
        return XP.get(self.difficulty, 10)

    @property
    def prereqs(self):
        return self.meta.get("prereqs", [])

    def read(self, name, default=""):
        p = self.path / name
        return p.read_text() if p.exists() else default

    def hints(self):
        text = self.read("hints.md")
        parts = [h.strip() for h in text.split("\n---\n")]
        return [h for h in parts if h]

    def mutants(self):
        d = self.path / "mutants"
        return sorted(d.glob("*.py")) if d.exists() else []

    def signatures(self):
        p = self.path / "signatures.json"
        return json.loads(p.read_text()) if p.exists() else {}


@dataclass
class Track:
    id: str
    title: str
    blurb: str
    icon: str
    exercises: list = field(default_factory=list)


def load_tracks(root: Path = ROOT):
    spec = json.loads((root / "tracks.json").read_text())
    tracks = []
    for t in spec["tracks"]:
        tr = Track(t["id"], t["title"], t.get("blurb", ""), t.get("icon", "*"))
        tdir = root / t["id"]
        for d in sorted(tdir.iterdir()) if tdir.exists() else []:
            mp = d / "meta.json"
            if not mp.exists():
                continue
            meta = json.loads(mp.read_text())
            tr.exercises.append(Exercise(d, meta, t["id"], meta.get("order", 999)))
        tr.exercises.sort(key=lambda e: (e.order, e.id))
        tracks.append(tr)
    return tracks


def all_exercises(root: Path = ROOT):
    return [e for t in load_tracks(root) for e in t.exercises]


def find(ex_id: str, root: Path = ROOT):
    exs = all_exercises(root)
    for e in exs:
        if e.id == ex_id:
            return e
    matches = [e for e in exs if ex_id in e.id]
    if len(matches) == 1:
        return matches[0]
    if matches:
        names = ", ".join(e.id for e in matches[:8])
        raise SystemExit(f"'{ex_id}' matches several exercises: {names}")
    raise SystemExit(f"no exercise called '{ex_id}'. Try: aigym list")
