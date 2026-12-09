"""Check runner shared by the CLI and the browser (Pyodide).

Pure Python + NumPy. No imports from the rest of the package, so the browser
can load this one file on its own.

An exercise's tests.py defines ``test_*`` functions that take the learner's
module ``m``. The first line of a test's docstring is the check's name shown
to the learner. Use the helpers below so failures read like advice, not
stack traces.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
import types

try:  # NumPy is optional for the harness itself.
    import numpy as np
except Exception:  # pragma: no cover
    np = None

__all__ = [
    "Fail", "check", "close", "same_shape", "raises", "unchanged",
    "num_grad", "gradcheck", "load_module", "run_checks", "diagnose",
]


class Fail(AssertionError):
    """A check failed. The message is shown to the learner as is."""


def check(cond, msg="check failed"):
    if not cond:
        raise Fail(msg)


def _fmt(x, limit=6):
    if np is not None and isinstance(x, np.ndarray):
        flat = x.ravel()
        body = np.array2string(flat[:limit], precision=5, separator=", ")
        more = "" if flat.size <= limit else f" ...({flat.size} values)"
        return f"array{list(x.shape)} {body}{more}"
    r = repr(x)
    return r if len(r) <= 120 else r[:117] + "..."


def close(got, want, rtol=1e-5, atol=1e-7, what="value"):
    """Assert that got is numerically close to want, with a readable diff."""
    if np is None:
        check(math.isclose(got, want, rel_tol=rtol, abs_tol=atol),
              f"{what}: got {got!r}, want {want!r}")
        return
    g = np.asarray(got, dtype=float) if not isinstance(got, np.ndarray) else got
    w = np.asarray(want, dtype=float) if not isinstance(want, np.ndarray) else want
    if g.shape != w.shape:
        raise Fail(f"{what}: shape is {tuple(g.shape)}, expected {tuple(w.shape)}")
    if not np.all(np.isfinite(g)) and np.all(np.isfinite(w)):
        bad = int(np.size(g) - np.count_nonzero(np.isfinite(g)))
        raise Fail(f"{what}: has {bad} nan/inf value(s); expected all finite "
                   f"(watch for overflow, log(0) or divide by zero)")
    if not np.allclose(g, w, rtol=rtol, atol=atol, equal_nan=True):
        diff = np.abs(g.astype(float) - w.astype(float))
        i = int(np.nanargmax(diff)) if diff.size else 0
        idx = np.unravel_index(i, diff.shape) if diff.ndim else ()
        gi = g[idx] if g.ndim else g
        wi = w[idx] if w.ndim else w
        where = f" at index {tuple(int(k) for k in idx)}" if g.ndim else ""
        raise Fail(f"{what}: off by up to {float(np.nanmax(diff)):.3g}{where} "
                   f"(got {float(gi):.6g}, want {float(wi):.6g})\n"
                   f"  got : {_fmt(g)}\n  want: {_fmt(w)}")


def same_shape(got, shape, what="output"):
    s = tuple(np.shape(got)) if np is not None else None
    check(s == tuple(shape), f"{what}: shape is {s}, expected {tuple(shape)}")


def raises(exc, fn, *args, msg=None, **kw):
    try:
        fn(*args, **kw)
    except exc:
        return
    except Exception as e:  # wrong exception type
        raise Fail(msg or f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise Fail(msg or f"expected {exc.__name__} to be raised")


def unchanged(fn, *arrays, what="input"):
    """Call fn(*arrays) and fail if it mutated any array argument."""
    copies = [a.copy() for a in arrays]
    out = fn(*arrays)
    for k, (a, c) in enumerate(zip(arrays, copies)):
        check(np.array_equal(a, c, equal_nan=True),
              f"your function changed {what} #{k + 1} in place; work on a copy")
    return out


def num_grad(f, x, eps=1e-6):
    """Central-difference gradient of scalar f at array x (float64)."""
    x = np.array(x, dtype=float)
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f(x)
        x[i] = old - eps
        fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def gradcheck(f, x, analytic, rtol=1e-4, atol=1e-6, what="gradient"):
    close(analytic, num_grad(f, x), rtol=rtol, atol=atol,
          what=f"{what} (vs numerical gradient)")


# ---------------------------------------------------------------- running

def load_module(source, name="solution", extra=None):
    """Exec source as a fresh module and register it in sys.modules."""
    mod = types.ModuleType(name)
    mod.__file__ = f"<{name}>"
    if extra:
        mod.__dict__.update(extra)
    sys.modules[name] = mod
    code = compile(source, f"{name}.py", "exec")
    exec(code, mod.__dict__)
    return mod


def _short_tb(e):
    frames = traceback.extract_tb(e.__traceback__)
    mine = [f for f in frames if f.filename in ("solution.py", "<solution>")]
    where = f" (your line {mine[-1].lineno}: {mine[-1].line})" if mine else ""
    return f"{type(e).__name__}: {e}{where}"


def run_checks(solution_src, tests_src, support_src=None, stop_after_s=None):
    """Run every test_* in tests_src against solution_src.

    Returns {"results": [...], "passed": n, "total": n, "load_error": str|None}.
    Each result is {name, title, status, message, ms} with status one of
    pass, fail, error, todo.
    """
    for k in ("solution", "support", "tests"):
        sys.modules.pop(k, None)
    out = {"results": [], "passed": 0, "total": 0, "load_error": None}
    if support_src:
        load_module(support_src, "support")
    try:
        m = load_module(solution_src, "solution")
    except Exception as e:  # syntax error, import error...
        if isinstance(e, SyntaxError):
            out["load_error"] = f"SyntaxError on line {e.lineno}: {e.msg}\n  {(e.text or '').rstrip()}"
        else:
            out["load_error"] = _short_tb(e)
        return out
    t = load_module(tests_src, "tests")
    tests = [(n, f) for n, f in t.__dict__.items()
             if n.startswith("test_") and callable(f)]
    start = time.perf_counter()
    for name, fn in tests:
        doc = (fn.__doc__ or "").strip().splitlines()
        title = doc[0] if doc else name[5:].replace("_", " ")
        t0 = time.perf_counter()
        try:
            if np is not None:
                with np.errstate(all="ignore"):
                    fn(m)
            else:
                fn(m)
            status, msg = "pass", ""
        except NotImplementedError:
            status, msg = "todo", "not implemented yet"
        except AssertionError as e:
            status, msg = "fail", str(e) or "assertion failed"
        except Exception as e:
            status, msg = "error", _short_tb(e)
        ms = (time.perf_counter() - t0) * 1000
        out["results"].append({"name": name, "title": title, "status": status,
                               "message": msg, "ms": round(ms, 2)})
        if stop_after_s and time.perf_counter() - start > stop_after_s:
            break
    out["total"] = len(tests)
    out["passed"] = sum(r["status"] == "pass" for r in out["results"])
    return out


def diagnose(result, signatures, mutant_notes):
    """Match the failing checks against known wrong solutions.

    signatures: {mutant: [failing test names]}; mutant_notes: {mutant: text}.
    Returns the note for the closest known bug, or None.
    """
    failing = {r["name"] for r in result.get("results", []) if r["status"] != "pass"}
    if not failing or not signatures:
        return None
    if any(r["status"] == "todo" for r in result["results"]):
        return None
    best, score = None, 0.0
    for mut, sig in signatures.items():
        s = set(sig)
        if not s:
            continue
        j = len(failing & s) / len(failing | s)
        if j > score:
            best, score = mut, j
    if best and score >= 0.6:
        return {"mutant": best, "note": mutant_notes.get(best, ""),
                "confidence": round(score, 2)}
    return None
