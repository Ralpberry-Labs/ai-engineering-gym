"""Tests for the gym itself: harness, diagnosis, progress, CLI and site build."""
import datetime as dt
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from aigym import harness as H  # noqa: E402

SOL = "def add(a, b):\n    return a + b\n"
TESTS = '''
from aigym.harness import check, close
def test_basic(m):
    """adds two numbers"""
    check(m.add(2, 3) == 5, "2 + 3 should be 5")
def test_float(m):
    """adds floats"""
    close(m.add(0.1, 0.2), 0.3)
def test_neg(m):
    check(m.add(-1, -1) == -2, "negatives")
'''


class Harness(unittest.TestCase):
    def test_pass(self):
        r = H.run_checks(SOL, TESTS)
        self.assertEqual((r["passed"], r["total"]), (3, 3))
        self.assertEqual(r["results"][0]["title"], "adds two numbers")
        self.assertEqual(r["results"][2]["title"], "neg")

    def test_statuses(self):
        r = H.run_checks("def add(a, b):\n    raise NotImplementedError\n", TESTS)
        self.assertTrue(all(x["status"] == "todo" for x in r["results"]))
        r = H.run_checks("def add(a, b):\n    return a - b\n", TESTS)
        self.assertEqual(r["results"][0]["status"], "fail")
        r = H.run_checks("def add(a, b):\n    return a.nope\n", TESTS)
        self.assertEqual(r["results"][0]["status"], "error")
        self.assertIn("your line 2", r["results"][0]["message"])

    def test_load_error(self):
        r = H.run_checks("def add(a, b)\n    return 1\n", TESTS)
        self.assertIn("SyntaxError on line 1", r["load_error"])

    def test_close_messages(self):
        with self.assertRaises(H.Fail) as c:
            H.close(np.array([1.0, 2.0]), np.array([1.0, 2.5]), what="dW")
        self.assertIn("dW: off by up to 0.5 at index (1,)", str(c.exception))
        with self.assertRaises(H.Fail) as c:
            H.close(np.ones(3), np.ones(4))
        self.assertIn("shape is (3,), expected (4,)", str(c.exception))
        with self.assertRaises(H.Fail) as c:
            H.close(np.array([np.inf]), np.array([1.0]))
        self.assertIn("nan/inf", str(c.exception))

    def test_gradcheck(self):
        x = np.array([0.3, -1.2, 2.0])
        H.gradcheck(lambda v: float((v ** 2).sum()), x, 2 * x)
        with self.assertRaises(H.Fail):
            H.gradcheck(lambda v: float((v ** 2).sum()), x, x)

    def test_unchanged(self):
        a = np.arange(3.0)

        def bad(v):
            v += 1
            return v

        with self.assertRaises(H.Fail):
            H.unchanged(bad, a)

    def test_diagnose(self):
        res = {"results": [{"name": "test_a", "status": "fail"}, {"name": "test_b", "status": "pass"},
                           {"name": "test_c", "status": "fail"}]}
        sigs = {"wrong_axis": ["test_a", "test_c"], "other": ["test_b"]}
        d = H.diagnose(res, sigs, {"wrong_axis": "axis bug"})
        self.assertEqual(d["mutant"], "wrong_axis")
        self.assertIsNone(H.diagnose(res, {"other": ["test_b"]}, {}))


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["AIGYM_TODAY"] = "2026-01-10"

    def tearDown(self):
        os.environ.pop("AIGYM_TODAY", None)
        self.tmp.cleanup()

    def test_srs_and_streak(self):
        from aigym.progress import Progress
        p = Progress(Path(self.tmp.name) / "p.json")
        self.assertIsNone(p.record("x", False))
        self.assertEqual(p.record("x", True), "first")
        self.assertEqual(p.data["exercises"]["x"]["due"], "2026-01-11")
        os.environ["AIGYM_TODAY"] = "2026-01-11"
        p.ex("x")["in_review"] = True
        self.assertEqual(p.record("x", True), "review")
        self.assertEqual(p.data["exercises"]["x"]["due"], "2026-01-14")
        self.assertEqual(p.streak(), (2, 2))
        p.save()
        self.assertTrue(Progress(p.path).passed("x"))

    def test_levels(self):
        from aigym.progress import Progress
        self.assertEqual(Progress.level(0)[0], 1)
        self.assertEqual(Progress.level(40)[0], 2)
        self.assertEqual(Progress.level(10 ** 9)[0], 10)


class CatalogAndCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["AIGYM_HOME"] = str(Path(self.tmp.name) / "home")
        os.environ["AIGYM_WORK"] = str(Path(self.tmp.name) / "work")
        import importlib
        import aigym.progress
        import aigym.cli
        importlib.reload(aigym.progress)
        importlib.reload(aigym.cli)
        self.cli = aigym.cli

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = self.cli.main(list(args))
        return code, buf.getvalue()

    def test_catalog_unique_ids_and_prereqs(self):
        from aigym.catalog import all_exercises
        exs = all_exercises()
        ids = [e.id for e in exs]
        self.assertGreaterEqual(len(ids), 1)
        self.assertEqual(len(ids), len(set(ids)))
        for e in exs:
            for p in e.prereqs:
                self.assertIn(p, ids, f"{e.id} needs unknown {p}")

    def test_start_check_pass(self):
        from aigym.catalog import find
        self.assertEqual(self.run_cli("start", "stable-softmax", "-q")[0], 0)
        code, out = self.run_cli("check")
        self.assertEqual(code, 1)
        self.assertIn("0/7", out)
        work = Path(os.environ["AIGYM_WORK"]) / "math" / "stable-softmax.py"
        work.write_text((find("stable-softmax").path / "solution.py").read_text())
        code, out = self.run_cli("check")
        self.assertEqual(code, 0)
        self.assertIn("PASSED", out)
        code, out = self.run_cli("check", "--json")
        self.assertEqual(json.loads(out)["passed"], 7)

    def test_diagnosis_in_cli(self):
        from aigym.catalog import find
        ex = find("stable-softmax")
        self.run_cli("start", "stable-softmax", "-q")
        work = Path(os.environ["AIGYM_WORK"]) / "math" / "stable-softmax.py"
        work.write_text((ex.path / "mutants" / "wrong_axis.py").read_text())
        _, out = self.run_cli("check")
        self.assertIn("diagnosis", out)

    def test_site_build(self):
        from aigym.site import build
        out = build(Path(self.tmp.name) / "site")
        cat = json.loads((out / "data" / "catalog.json").read_text())
        self.assertEqual(cat["total"], sum(len(t["exercises"]) for t in cat["tracks"]))
        self.assertTrue((out / "py" / "harness.py").exists())
        self.assertTrue((out / "data" / "ex" / "stable-softmax.json").exists())


if __name__ == "__main__":
    unittest.main()
