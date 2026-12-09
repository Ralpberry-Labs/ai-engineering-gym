/* Runs learner code with Pyodide + NumPy, off the main thread. */
importScripts("https://cdn.jsdelivr.net/pyodide/v0.27.2/full/pyodide.js");

let ready = (async () => {
  const py = await loadPyodide();
  await py.loadPackage("numpy");
  const harness = await (await fetch("py/harness.py")).text();
  py.FS.mkdirTree("/home/pyodide/aigym");
  py.FS.writeFile("/home/pyodide/aigym/__init__.py", "");
  py.FS.writeFile("/home/pyodide/aigym/harness.py", harness);
  py.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
  await py.runPythonAsync("import numpy, aigym.harness");
  return py;
})();

self.onmessage = async (e) => {
  const { id, solution, tests, support } = e.data;
  try {
    const py = await ready;
    if (e.data.warmup) { self.postMessage({ id, ready: true }); return; }
    py.globals.set("_sol", solution);
    py.globals.set("_tests", tests);
    py.globals.set("_support", support || null);
    const out = py.runPython(`
import json, io, sys, contextlib
from aigym.harness import run_checks
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    _res = run_checks(_sol, _tests, _support)
_res["stdout"] = _buf.getvalue()[-4000:]
json.dumps(_res)
`);
    self.postMessage({ id, result: JSON.parse(out) });
  } catch (err) {
    self.postMessage({ id, error: String(err) });
  }
};
