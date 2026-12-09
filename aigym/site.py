"""Build the static browser gym (GitHub Pages ready) into an output folder."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import __version__
from .catalog import PKG, load_tracks

WEB = PKG.parent / "web"
if not WEB.exists():  # installed as a package
    WEB = PKG / "web"


def build(out: Path) -> Path:
    out = out.resolve()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(WEB, out)
    (out / ".nojekyll").write_text("")
    (out / "py").mkdir(exist_ok=True)
    shutil.copy(PKG / "harness.py", out / "py" / "harness.py")
    exdir = out / "data" / "ex"
    exdir.mkdir(parents=True, exist_ok=True)
    catalog = {"version": __version__, "tracks": []}
    total = 0
    for tr in load_tracks():
        items = []
        for ex in tr.exercises:
            m = ex.meta
            items.append({k: m.get(k) for k in
                          ("id", "title", "difficulty", "minutes", "tags", "summary", "prereqs")}
                         | {"xp": ex.xp, "track": tr.id})
            payload = {
                "id": ex.id, "track": tr.id, "meta": m,
                "problem": ex.read("problem.md"), "starter": ex.read("starter.py"),
                "tests": ex.read("tests.py"), "support": ex.read("support.py") or None,
                "hints": ex.hints(), "notes": ex.read("notes.md"),
                "solution": ex.read("solution.py"), "signatures": ex.signatures(),
            }
            (exdir / f"{ex.id}.json").write_text(json.dumps(payload))
            total += 1
        catalog["tracks"].append({"id": tr.id, "title": tr.title, "blurb": tr.blurb,
                                  "icon": tr.icon, "exercises": items})
    catalog["total"] = total
    (out / "data" / "catalog.json").write_text(json.dumps(catalog))
    return out
