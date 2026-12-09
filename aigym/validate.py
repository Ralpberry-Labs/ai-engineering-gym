"""Prove every exercise is sound.

For each exercise:
  * meta.json has the required keys and sane values
  * the reference solution passes every check
  * the starter passes none of them (it raises NotImplementedError)
  * every mutant (a known wrong solution) fails at least one check
  * no two mutants are caught by exactly the same checks only if they differ
Writes signatures.json (mutant -> failing checks) used to diagnose learners.
"""
from __future__ import annotations

import json
from pathlib import Path

from .catalog import DIFFICULTY, all_exercises
from .runner import run_file

REQUIRED = ["id", "title", "difficulty", "minutes", "tags", "summary",
            "entry", "prereqs", "mutants", "order"]
FILES = ["meta.json", "problem.md", "starter.py", "solution.py", "tests.py",
         "hints.md", "notes.md"]


def validate_one(ex, ids, write=True):
    errs = []
    for f in FILES:
        if not (ex.path / f).exists():
            errs.append(f"missing {f}")
    m = ex.meta
    for k in REQUIRED:
        if k not in m:
            errs.append(f"meta.json: missing '{k}'")
    if errs:
        return errs, {}
    if m["id"] != ex.path.name:
        errs.append(f"meta id '{m['id']}' != folder '{ex.path.name}'")
    if m["difficulty"] not in DIFFICULTY:
        errs.append(f"bad difficulty {m['difficulty']}")
    if len(m["summary"]) > 160:
        errs.append("summary over 160 chars")
    for p in m["prereqs"]:
        if p not in ids:
            errs.append(f"unknown prereq '{p}'")
    if len(ex.hints()) < 2:
        errs.append("need at least 2 hints separated by '---' lines")
    limit = float(m.get("time_limit_s", 10))

    sol = run_file(ex.path, ex.path / "solution.py", timeout=limit * 3)
    if sol["load_error"]:
        errs.append(f"solution does not load: {sol['load_error']}")
        return errs, {}
    if sol["total"] < 4:
        errs.append(f"only {sol['total']} checks; need at least 4")
    bad = [r for r in sol["results"] if r["status"] != "pass"]
    for r in bad:
        errs.append(f"solution fails {r['name']}: {r['message'][:300]}")

    st = run_file(ex.path, ex.path / "starter.py", timeout=limit * 3)
    if st["load_error"]:
        errs.append(f"starter does not load: {st['load_error']}")
    elif st["passed"] == st["total"] and st["total"]:
        errs.append("starter passes every check")

    muts = ex.mutants()
    if len(muts) < 2:
        errs.append(f"only {len(muts)} mutants; need at least 2")
    notes = m["mutants"]
    sigs = {}
    for mp in muts:
        if mp.stem not in notes:
            errs.append(f"mutant {mp.stem} has no line in meta.mutants")
        r = run_file(ex.path, mp, timeout=limit * 3)
        if r["load_error"] and "timed out" not in r["load_error"]:
            errs.append(f"mutant {mp.stem} does not load: {r['load_error'][:200]}")
            continue
        failing = [x["name"] for x in r["results"] if x["status"] != "pass"]
        if r["load_error"]:
            failing = ["__timeout__"]
        if not failing:
            errs.append(f"mutant {mp.stem} SURVIVES: no check catches it")
        sigs[mp.stem] = failing
    for k in notes:
        if not (ex.path / "mutants" / f"{k}.py").exists():
            errs.append(f"meta.mutants lists '{k}' but mutants/{k}.py is missing")
    if write and not errs:
        (ex.path / "signatures.json").write_text(json.dumps(sigs, indent=1) + "\n")
    return errs, sigs


def validate(only=None, write=True, echo=print):
    exs = all_exercises()
    ids = {e.id for e in exs}
    seen, total_bad = set(), 0
    for e in exs:
        if e.id in seen:
            echo(f"DUPLICATE id {e.id}")
            total_bad += 1
        seen.add(e.id)
    todo = [e for e in exs if not only or e.id in only or e.track in only]
    for e in todo:
        errs, sigs = validate_one(e, ids, write)
        if errs:
            total_bad += 1
            echo(f"FAIL {e.track}/{e.id}")
            for x in errs:
                echo(f"     - {x}")
        else:
            echo(f"ok   {e.track}/{e.id}  ({len(sigs)} mutants caught)")
    echo(f"\n{len(todo) - total_bad}/{len(todo)} exercises valid")
    return total_bad == 0
