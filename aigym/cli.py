"""aigym: the command-line gym for AI engineers."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__
from . import term as T
from .catalog import DIFFICULTY, ROOT, all_exercises, find, load_tracks
from .harness import diagnose
from .progress import WORK, Progress, today, work_file
from .runner import run_file

DIFF_TAG = {"easy": T.green("easy"), "medium": T.yellow("med "), "hard": T.red("hard")}


# ------------------------------------------------------------------ helpers

def current(prog, arg):
    if arg:
        if arg.endswith(".py") and Path(arg).exists():
            stem = Path(arg).stem
            return find(stem), Path(arg)
        ex = find(arg)
        return ex, work_file(ex)
    if not prog.data.get("current"):
        raise SystemExit("no current exercise. Start one: aigym start <id>  (see aigym list)")
    ex = find(prog.data["current"])
    return ex, work_file(ex)


def status_icon(prog, ex):
    e = prog.data["exercises"].get(ex.id)
    if e and e.get("passed"):
        return T.OK
    if e and e.get("attempts"):
        return T.yellow("◐")
    return T.dim("·")


def unlocked(prog, ex):
    return all(prog.passed(p) for p in ex.prereqs)


def recommend(prog, exs):
    due = prog.due(exs)
    if due:
        return due[0], "due for review"
    cur = prog.data.get("current")
    if cur and not prog.passed(cur):
        return find(cur), "in progress"
    for ex in exs:
        if not prog.passed(ex.id) and unlocked(prog, ex):
            return ex, "next unlocked"
    return None, ""


def print_report(ex, res, prog=None, elapsed=None):
    if res.get("load_error"):
        print(f"  {T.ERR} {T.bold('your file did not load')}")
        for line in res["load_error"].splitlines():
            print("    " + T.red(line))
        return False
    for r in res["results"]:
        ms = T.dim(f"{r['ms']:.0f}ms") if r["ms"] >= 50 else ""
        print(f"  {T.ICON[r['status']]} {r['title']} {ms}")
        if r["status"] in ("fail", "error"):
            for line in r["message"].splitlines():
                print("      " + (T.red(line) if r["status"] == "error" else T.yellow(line)))
    n, tot = res["passed"], res["total"]
    ok = tot > 0 and n == tot
    print()
    print(f"  {T.bar(n / max(tot, 1))}  {T.bold(f'{n}/{tot}')} checks")
    if res.get("stdout", "").strip():
        print(T.dim("  your prints:\n    ") + T.dim(res["stdout"].strip()[-600:].replace("\n", "\n    ")))
    if not ok:
        d = diagnose(res, ex.signatures(), ex.meta.get("mutants", {}))
        if d:
            print(f"\n  {T.magenta('◆ diagnosis')}  this failure pattern matches a classic bug:")
            print(f"    {T.bold(d['note'])}")
        if any(r["status"] == "todo" for r in res["results"]):
            print(T.dim("\n  Some functions still raise NotImplementedError."))
        print(T.dim("  Stuck? aigym hint   ·   aigym tutor   ·   aigym check --watch"))
    return ok


# ------------------------------------------------------------------ commands

def cmd_list(a, prog):
    for tr in load_tracks():
        if a.track and tr.id != a.track:
            continue
        done = sum(prog.passed(e.id) for e in tr.exercises)
        print(T.rule(f"{tr.icon} {tr.title}  {done}/{len(tr.exercises)}"))
        for ex in tr.exercises:
            p = prog.passed(ex.id)
            if (a.todo and p) or (a.done and not p):
                continue
            if a.difficulty and ex.difficulty != a.difficulty:
                continue
            lock = "" if unlocked(prog, ex) else T.dim(" 🔒")
            print(f"  {status_icon(prog, ex)} {DIFF_TAG[ex.difficulty]} {T.bold(ex.id):<38} "
                  f"{T.dim(str(ex.meta['minutes']) + 'm')}  {ex.title}{lock}")
    print(T.dim("\n  aigym show <id> · aigym start <id> · aigym next"))


def cmd_show(a, prog):
    ex = find(a.id) if a.id else current(prog, None)[0]
    print(T.rule(f"{ex.track}/{ex.id} · {ex.difficulty} · ~{ex.meta['minutes']} min · {ex.xp} XP"))
    print(T.md(ex.read("problem.md")))
    if ex.prereqs:
        print(T.dim(f"\n  builds on: {', '.join(ex.prereqs)}"))
    print(T.dim(f"\n  aigym start {ex.id}"))


def cmd_start(a, prog):
    ex = find(a.id)
    wf = work_file(ex)
    wf.parent.mkdir(parents=True, exist_ok=True)
    if wf.exists() and not a.fresh:
        print(f"  {T.dim('keeping your existing file')}")
    else:
        shutil.copy(ex.path / "starter.py", wf)
    for extra in ("support.py",):
        if (ex.path / extra).exists():
            shutil.copy(ex.path / extra, wf.parent / extra)
    prog.data["current"] = ex.id
    prog.save()
    if not a.quiet:
        cmd_show(argparse.Namespace(id=ex.id), prog)
    print(T.rule())
    print(f"  Your file: {T.bold(str(wf))}")
    print(f"  Then run:  {T.cyan('aigym check')}   (or {T.cyan('aigym check --watch')} to re-run on save)")
    if a.edit:
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
        subprocess.call([editor, str(wf)])


def run_and_record(ex, path, prog, quiet=False):
    t0 = time.perf_counter()
    res = run_file(ex.path, path, timeout=float(ex.meta.get("time_limit_s", 10)) * 3)
    ms = (time.perf_counter() - t0) * 1000
    ok = res["total"] > 0 and res["passed"] == res["total"] and not res["load_error"]
    if quiet:
        return ok, res, None
    print(T.rule(f"{ex.title}"))
    print_report(ex, res)
    xp_before = prog.xp(all_exercises())
    event = prog.record(ex.id, ok, ms)
    prog.save()
    if ok:
        xp_after = prog.xp(all_exercises())
        lv, name, lo, hi = Progress.level(xp_after)
        msg = {"first": "PASSED", "review": "REVIEW PASSED"}.get(event, "still passing")
        print(f"\n  {T.green(T.bold('★ ' + msg))}  +{xp_after - xp_before} XP  "
              f"·  level {lv} {T.bold(name)} ({xp_after}/{hi} XP)")
        iv = prog.data.get("interview")
        if iv and iv.get("id") == ex.id:
            mins = (time.time() - iv["start"]) / 60
            budget = iv["minutes"]
            tag = T.green("inside") if mins <= budget else T.red("over")
            print(f"  interview time {mins:.1f} min ({tag} the {budget} min budget)")
            prog.data["interview"] = None
            prog.save()
        if event == "first":
            print(T.dim(f"  read why it matters: aigym notes {ex.id}   ·   compare: aigym solution {ex.id}"))
            nxt, why = recommend(prog, all_exercises())
            if nxt:
                print(T.dim(f"  next ({why}): aigym start {nxt.id}"))
    return ok, res, event


def cmd_check(a, prog):
    ex, path = current(prog, a.target)
    if a.file:
        path = Path(a.file)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: aigym start {ex.id}")
    if a.json:
        res = run_file(ex.path, path, timeout=float(ex.meta.get("time_limit_s", 10)) * 3)
        res["diagnosis"] = diagnose(res, ex.signatures(), ex.meta.get("mutants", {}))
        print(json.dumps(res, indent=1))
        return 0 if res["total"] and res["passed"] == res["total"] else 1
    if not a.watch:
        ok, _, _ = run_and_record(ex, path, prog)
        return 0 if ok else 1
    print(T.dim(f"watching {path} (Ctrl-C to stop)"))
    last = None
    try:
        while True:
            m = path.stat().st_mtime
            if m != last:
                last = m
                print("\033[2J\033[H" if T.COLOR else "", end="")
                run_and_record(ex, path, Progress())
                print(T.dim(f"\n  watching {path.name} · {dt.datetime.now():%H:%M:%S}"))
            time.sleep(0.4)
    except KeyboardInterrupt:
        print()
    return 0


def cmd_hint(a, prog):
    ex, _ = current(prog, a.id)
    hints = ex.hints()
    e = prog.ex(ex.id)
    if a.all:
        e["hints"] = len(hints)
    elif e["hints"] < len(hints):
        e["hints"] += 1
    prog.save()
    for i, h in enumerate(hints[: max(e["hints"], 1)], 1):
        print(T.rule(f"hint {i}/{len(hints)}"))
        print(T.md(h))
    left = len(hints) - e["hints"]
    print(T.dim(f"\n  {left} more hint(s). Each hint costs 2 XP on this exercise." if left else
                "\n  That's every hint. Still stuck? aigym tutor"))


def cmd_solution(a, prog):
    ex, _ = current(prog, a.id)
    if not prog.passed(ex.id) and not a.force:
        raise SystemExit("Pass the exercise first (or use --force; it is better to struggle a bit).")
    print(T.rule(f"reference solution · {ex.id}"))
    print(ex.read("solution.py"))


def cmd_notes(a, prog):
    ex, _ = current(prog, a.id)
    print(T.rule(f"why it matters · {ex.title}"))
    print(T.md(ex.read("notes.md")))


def cmd_next(a, prog):
    ex, why = recommend(prog, all_exercises())
    if not ex:
        print("  Everything passed and nothing is due. You finished the gym.")
        return
    print(f"  {T.bold(ex.title)}  {T.dim(f'({why})')}")
    print(f"  {ex.meta['summary']}")
    print(T.cyan(f"\n  aigym start {ex.id}"))


def heat(prog, weeks=16):
    days = set(prog.data["days"])
    end = today()
    start = end - dt.timedelta(days=end.weekday() + 7 * (weeks - 1))
    rows = []
    for wd in range(7):
        row = ""
        for w in range(weeks):
            d = start + dt.timedelta(days=7 * w + wd)
            if d > end:
                row += " "
            else:
                row += T.green("■") if d.isoformat() in days else T.dim("□")
        rows.append("  " + "MTWTFSS"[wd] + " " + row)
    return "\n".join(rows)


def cmd_progress(a, prog):
    exs = all_exercises()
    xp = prog.xp(exs)
    lv, name, lo, hi = Progress.level(xp)
    cur, best = prog.streak()
    done = sum(prog.passed(e.id) for e in exs)
    print(T.rule("your progress"))
    print(f"  level {T.bold(str(lv))} · {T.bold(name)}   {T.bar((xp - lo) / max(hi - lo, 1), 20)} {xp}/{hi} XP")
    print(f"  passed {T.bold(str(done))}/{len(exs)}   streak {T.bold(str(cur))} day(s) (best {best})"
          f"   reviews due {T.bold(str(len(prog.due(exs))))}")
    print()
    for tr in load_tracks():
        n = len(tr.exercises)
        k = sum(prog.passed(e.id) for e in tr.exercises)
        print(f"  {tr.icon} {tr.title:<30} {T.bar(k / max(n, 1), 20)} {k}/{n}")
    print("\n" + heat(prog))


def cmd_review(a, prog):
    exs = all_exercises()
    if a.id:
        ex = find(a.id)
        if not prog.passed(ex.id):
            raise SystemExit("Only passed exercises can be reviewed.")
        wf = work_file(ex)
        if wf.exists():
            keep = wf.with_suffix(f".{today().isoformat()}.py")
            shutil.copy(wf, keep)
            print(T.dim(f"  saved your old version as {keep.name}"))
        wf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ex.path / "starter.py", wf)
        prog.ex(ex.id)["in_review"] = True
        prog.data["current"] = ex.id
        prog.save()
        print(f"  {T.bold('Rebuild it from a blank file')}: {wf}")
        print(T.dim("  Recalling it from memory is what makes it stick. Then: aigym check"))
        return
    due = prog.due(exs)
    if not due:
        print("  Nothing due. Spaced reviews show up 1, 3, 7, 16, 35 and 80 days after a pass.")
        return
    print(T.rule(f"{len(due)} due for review"))
    for ex in due:
        print(f"  {T.yellow('↻')} {ex.id:<34} {ex.title}")
    print(T.dim(f"\n  aigym review {due[0].id}"))


def cmd_interview(a, prog):
    exs = [e for e in all_exercises() if DIFFICULTY[e.difficulty] >= 2
           and (not a.track or e.track == a.track)]
    pool = [e for e in exs if not prog.passed(e.id)] or exs
    ex = random.Random(a.seed).choice(pool)
    minutes = a.minutes or max(15, int(ex.meta["minutes"] * 1.2))
    prog.data["interview"] = {"id": ex.id, "start": time.time(), "minutes": minutes}
    prog.save()
    print(T.rule(f"mock interview · {minutes} minutes · no hints"))
    cmd_start(argparse.Namespace(id=ex.id, fresh=True, quiet=False, edit=False), prog)


def cmd_bench(a, prog):
    ex, path = current(prog, a.id)

    def timed(p):
        best = 1e9
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            r = run_file(ex.path, p, timeout=60)
            best = min(best, (time.perf_counter() - t0) * 1000)
        return best, r

    yours, ry = timed(path)
    ref, _ = timed(ex.path / "solution.py")
    ok = ry["total"] and ry["passed"] == ry["total"]
    print(T.rule(f"bench · {ex.id}"))
    print(f"  yours      {yours:8.1f} ms {'' if ok else T.red('(not passing yet)')}")
    print(f"  reference  {ref:8.1f} ms")
    ratio = yours / ref
    print(f"  {'faster' if ratio < 1 else 'slower'} by {max(ratio, 1 / ratio):.2f}x"
          + (T.dim("  (vectorize: loops over array elements are the usual cause)") if ratio > 2 else ""))


def cmd_tutor(a, prog):
    from .tutor import ask
    ex, path = current(prog, a.id)
    if not path.exists():
        raise SystemExit(f"start it first: aigym start {ex.id}")
    res = run_file(ex.path, path, timeout=30)
    lines = [res["load_error"]] if res.get("load_error") else [
        f"[{r['status']}] {r['title']}: {r['message']}" for r in res["results"]]
    print(T.dim("  asking the tutor…"))
    text, err = ask(ex.read("problem.md"), path.read_text(), "\n".join(lines))
    print(T.rule("tutor"))
    print(T.yellow(err) if err else text)


def cmd_capstone(a, prog):
    from . import capstone
    if a.which == "mlp":
        capstone.mlp(steps=a.steps)
    else:
        if not a.query:
            raise SystemExit('give a query: aigym capstone search "why subtract the max in softmax"')
        capstone.search(" ".join(a.query))


def cmd_validate(a, prog):
    from .validate import validate
    ok = validate(a.ids or None, write=not a.dry)
    return 0 if ok else 1


def cmd_site(a, prog):
    from .site import build
    out = build(Path(a.out))
    print(f"  built {out}")
    if a.serve:
        import http.server
        import functools
        h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(out))
        print(f"  serving http://127.0.0.1:{a.port}  (Ctrl-C to stop)")
        http.server.ThreadingHTTPServer(("127.0.0.1", a.port), h).serve_forever()


def cmd_card(a, prog):
    """Write an SVG progress card you can put in your own README."""
    exs = all_exercises()
    xp = prog.xp(exs)
    lv, name, lo, hi = Progress.level(xp)
    tracks = load_tracks()
    rows = ""
    for i, tr in enumerate(tracks):
        n = len(tr.exercises) or 1
        k = sum(prog.passed(e.id) for e in tr.exercises)
        y = 92 + i * 24
        rows += (f'<text x="24" y="{y}" class="t">{tr.title}</text>'
                 f'<rect x="250" y="{y - 11}" width="200" height="12" rx="6" fill="#1f2a37"/>'
                 f'<rect x="250" y="{y - 11}" width="{200 * k / n:.1f}" height="12" rx="6" fill="#34d399"/>'
                 f'<text x="462" y="{y}" class="t">{k}/{len(tr.exercises)}</text>')
    h = 92 + len(tracks) * 24
    cur, _ = prog.streak()
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="{h}" viewBox="0 0 520 {h}">
<style>.t{{font:13px ui-sans-serif,system-ui;fill:#cbd5e1}}.h{{font:700 18px ui-sans-serif,system-ui;fill:#f8fafc}}.s{{font:12px ui-sans-serif,system-ui;fill:#94a3b8}}</style>
<rect width="520" height="{h}" rx="14" fill="#0b1220"/>
<text x="24" y="36" class="h">AI Engineering Gym · Level {lv} {name}</text>
<text x="24" y="58" class="s">{xp} XP · {sum(prog.passed(e.id) for e in exs)}/{len(exs)} exercises · {cur}-day streak</text>
{rows}</svg>'''
    Path(a.out).write_text(svg)
    print(f"  wrote {a.out}  ·  add to your README: ![my AI gym progress]({a.out})")


def cmd_doctor(a, prog):
    import platform
    print(T.rule("doctor"))
    print(f"  aigym {__version__} · python {platform.python_version()} · {sys.executable}")
    try:
        import numpy
        print(f"  {T.OK} numpy {numpy.__version__}")
    except ImportError:
        print(f"  {T.BAD} numpy missing: pip install numpy")
    print(f"  {T.OK} exercises: {len(all_exercises())} in {ROOT}")
    print(f"  {T.OK} workspace: {WORK}")
    print(f"  {T.OK} progress:  {prog.path}")
    try:
        import anthropic  # noqa: F401
        print(f"  {T.OK} tutor ready (anthropic SDK installed)")
    except ImportError:
        print(f"  {T.dim('○ tutor off: pip install \"ai-engineering-gym[tutor]\"')}")


def cmd_export(a, prog):
    print(json.dumps(prog.data, indent=1))


def cmd_reset(a, prog):
    ex = find(a.id)
    prog.data["exercises"].pop(ex.id, None)
    wf = work_file(ex)
    if wf.exists():
        wf.rename(wf.with_suffix(".bak.py"))
    prog.save()
    print(f"  reset {ex.id} (your file was kept as {wf.with_suffix('.bak.py').name})")


# ------------------------------------------------------------------ parser

def build_parser():
    p = argparse.ArgumentParser(prog="aigym", description="Build AI systems from scratch, one checked exercise at a time.")
    p.add_argument("--version", action="version", version=f"aigym {__version__}")
    s = p.add_subparsers(dest="cmd")

    def add(name, fn, help_, aliases=()):
        sp = s.add_parser(name, help=help_, aliases=list(aliases))
        sp.set_defaults(fn=fn)
        return sp

    sp = add("list", cmd_list, "list exercises", ["ls"])
    sp.add_argument("--track", "-t")
    sp.add_argument("--difficulty", "-d", choices=list(DIFFICULTY))
    sp.add_argument("--todo", action="store_true")
    sp.add_argument("--done", action="store_true")
    add("show", cmd_show, "show a problem").add_argument("id", nargs="?")
    sp = add("start", cmd_start, "copy the starter into your workspace")
    sp.add_argument("id")
    sp.add_argument("--fresh", action="store_true", help="overwrite your file with the starter")
    sp.add_argument("--edit", "-e", action="store_true", help="open in $EDITOR")
    sp.add_argument("--quiet", "-q", action="store_true")
    sp = add("check", cmd_check, "run the checks on your solution", ["c"])
    sp.add_argument("target", nargs="?", help="exercise id or path to a .py file")
    sp.add_argument("--file", "-f")
    sp.add_argument("--watch", "-w", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp = add("hint", cmd_hint, "reveal the next hint")
    sp.add_argument("id", nargs="?")
    sp.add_argument("--all", action="store_true")
    sp = add("solution", cmd_solution, "show the reference solution (after a pass)")
    sp.add_argument("id", nargs="?")
    sp.add_argument("--force", action="store_true")
    add("notes", cmd_notes, "why it matters in production").add_argument("id", nargs="?")
    add("next", cmd_next, "what to do next")
    add("progress", cmd_progress, "XP, level, streak, per-track bars", ["stats"])
    add("review", cmd_review, "spaced review: rebuild passed exercises from blank").add_argument("id", nargs="?")
    sp = add("interview", cmd_interview, "timed mock-interview problem")
    sp.add_argument("--track", "-t")
    sp.add_argument("--minutes", type=int)
    sp.add_argument("--seed", type=int)
    sp = add("bench", cmd_bench, "time your solution against the reference")
    sp.add_argument("id", nargs="?")
    sp.add_argument("--repeat", type=int, default=3)
    add("tutor", cmd_tutor, "Socratic hint from Claude about your failing code").add_argument("id", nargs="?")
    sp = add("capstone", cmd_capstone, "run a real system built from your own code")
    sp.add_argument("which", choices=["mlp", "search"])
    sp.add_argument("query", nargs="*")
    sp.add_argument("--steps", type=int, default=400)
    sp = add("validate", cmd_validate, "authors: prove exercises are sound")
    sp.add_argument("ids", nargs="*")
    sp.add_argument("--dry", action="store_true")
    sp = add("site", cmd_site, "build (and serve) the browser version")
    sp.add_argument("--out", default="docs")
    sp.add_argument("--serve", action="store_true")
    sp.add_argument("--port", type=int, default=8765)
    add("card", cmd_card, "write an SVG progress card").add_argument("--out", default="aigym-card.svg")
    add("doctor", cmd_doctor, "check your setup")
    add("export", cmd_export, "print your progress as JSON")
    add("reset", cmd_reset, "forget progress on one exercise").add_argument("id")
    return p


def main(argv=None):
    p = build_parser()
    a = p.parse_args(argv)
    if not getattr(a, "fn", None):
        prog = Progress()
        print(T.bold("AI Engineering Gym") + T.dim(f"  v{__version__}"))
        cmd_progress(a, prog)
        print()
        cmd_next(a, prog)
        print(T.dim("\n  aigym --help for every command"))
        return 0
    try:
        return a.fn(a, Progress()) or 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
