"""Run an exercise's checks against a file in a child process (with a timeout).

    python -m aigym.runner <exercise_dir> <solution.py>   -> JSON on stdout
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def run_file(ex_dir: Path, solution: Path, timeout: float = 10.0) -> dict:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = pkg_parent + os.pathsep + env.get("PYTHONPATH", "")
    try:
        p = subprocess.run(
            [sys.executable, "-m", "aigym.runner", str(ex_dir), str(solution)],
            capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"results": [], "passed": 0, "total": 0,
                "load_error": f"timed out after {timeout:g}s: look for an infinite loop "
                              f"or a far slower algorithm than needed"}
    lines = [l for l in p.stdout.splitlines() if l.startswith("{\"results\"")]
    if not lines:
        err = (p.stderr or p.stdout).strip().splitlines()[-6:]
        return {"results": [], "passed": 0, "total": 0,
                "load_error": "runner crashed:\n" + "\n".join(err)}
    out = json.loads(lines[-1])
    out["stdout"] = "\n".join(l for l in p.stdout.splitlines()
                              if not l.startswith("{\"results\""))[-4000:]
    return out


def _main(argv):
    ex_dir, sol = Path(argv[0]), Path(argv[1])
    from aigym.harness import run_checks
    support = ex_dir / "support.py"
    res = run_checks(sol.read_text(), (ex_dir / "tests.py").read_text(),
                     support.read_text() if support.exists() else None)
    sys.stdout.write("\n" + json.dumps(res) + "\n")


if __name__ == "__main__":
    _main(sys.argv[1:])
