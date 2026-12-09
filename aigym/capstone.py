"""Capstones: run real systems built from the learner's own passed exercises.

  aigym capstone mlp            train a neural net on a spiral with YOUR layers
  aigym capstone search "q"     hybrid search over the course with YOUR retriever
"""
from __future__ import annotations

import hashlib
import importlib.util
import re

import numpy as np

from . import term as T
from .catalog import find, all_exercises
from .progress import Progress, work_file


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parts(ids, prog):
    """For each exercise id, load the learner's passed file, else the reference."""
    mods, yours = {}, []
    for ex_id in ids:
        ex = find(ex_id)
        wf = work_file(ex)
        if prog.passed(ex.id) and wf.exists():
            try:
                mods[ex_id] = _load(wf, f"yours_{ex.id.replace('-', '_')}")
                yours.append(ex_id)
                continue
            except Exception as e:  # noqa: BLE001
                print(T.yellow(f"  could not load your {ex_id} ({e}); using the reference"))
        mods[ex_id] = _load(ex.path / "solution.py", f"ref_{ex.id.replace('-', '_')}")
    return mods, yours


def _show_parts(ids, yours):
    print(T.rule("parts"))
    for i in ids:
        tag = T.green("yours    ") if i in yours else T.dim("reference")
        print(f"  {tag}  {i}")
    print(f"\n  {len(yours)}/{len(ids)} parts built by you. "
          + ("" if len(yours) == len(ids) else T.dim("Pass the rest to make it 100% yours.")))


# ------------------------------------------------------------------ mlp

def spiral(n=100, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X, y = np.zeros((n * k, 2)), np.zeros(n * k, dtype=int)
    for j in range(k):
        r = np.linspace(0.0, 1, n)
        t = np.linspace(j * 4, (j + 1) * 4, n) + rng.normal(size=n) * 0.2
        X[j * n:(j + 1) * n] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[j * n:(j + 1) * n] = j
    return X, y


def spark(vals, n=48):
    ticks = "▁▂▃▄▅▆▇█"
    v = np.asarray(vals)[np.linspace(0, len(vals) - 1, n).astype(int)]
    lo, hi = v.min(), v.max()
    return "".join(ticks[int((x - lo) / (hi - lo + 1e-12) * 7)] for x in v)


def mlp(steps=400, hidden=64, lr=0.02, seed=0):
    ids = ["linear-layer", "activations", "softmax-cross-entropy", "adam-optimizer"]
    prog = Progress()
    m, yours = parts(ids, prog)
    L, A, C, O = (m[i] for i in ids)
    _show_parts(ids, yours)
    X, y = spiral()
    rng = np.random.default_rng(seed)
    p = {"W1": rng.normal(size=(2, hidden)) * np.sqrt(2 / 2), "b1": np.zeros(hidden),
         "W2": rng.normal(size=(hidden, 3)) * np.sqrt(2 / hidden), "b2": np.zeros(3)}
    state = O.adam_init(p)
    losses = []

    def forward(params, Xb):
        h = L.linear_forward(Xb, params["W1"], params["b1"])
        a = A.relu_forward(h)
        return h, a, L.linear_forward(a, params["W2"], params["b2"])

    print(T.rule("training a 2-layer MLP on a 3-arm spiral"))
    for step in range(steps + 1):
        h, a, logits = forward(p, X)
        loss, dlogits = C.softmax_cross_entropy(logits, y)
        da, dW2, db2 = L.linear_backward(dlogits, a, p["W2"])
        dh = A.relu_backward(da, h)
        _, dW1, db1 = L.linear_backward(dh, X, p["W1"])
        g = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
        p, state = O.adam_step(p, g, state, lr=lr)
        losses.append(float(loss))
        if step % 100 == 0:
            acc = (logits.argmax(1) == y).mean()
            print(f"  step {step:4d}  loss {loss:.4f}  accuracy {acc:6.1%}")
    acc = (forward(p, X)[2].argmax(1) == y).mean()
    print(f"\n  loss curve  {T.cyan(spark(losses))}")
    # decision boundary map
    print(T.rule("what your network learned"))
    cols, rows = 60, 24
    gx, gy = np.meshgrid(np.linspace(-1.1, 1.1, cols), np.linspace(1.1, -1.1, rows))
    pred = forward(p, np.c_[gx.ravel(), gy.ravel()])[2].argmax(1).reshape(rows, cols)
    paint = [T.red, T.green, T.blue]
    pts = {}
    for (px, py), lab in zip(X, y):
        c = int((px + 1.1) / 2.2 * (cols - 1))
        r = int((1.1 - py) / 2.2 * (rows - 1))
        pts[(r, c)] = lab
    for r in range(rows):
        line = ""
        for c in range(cols):
            if (r, c) in pts:
                line += T.bold(paint[pts[(r, c)]]("●"))
            else:
                line += paint[pred[r, c]]("·")
        print("  " + line)
    verdict = T.green("solved") if acc > 0.95 else T.yellow("keep tuning")
    print(f"\n  final accuracy {acc:.1%}  {verdict}")
    return acc


# ------------------------------------------------------------------ search

STOP = set("""a an and are as at be before by can do does for from how i if in into is it its
of on or so that the their then this to was we what when where which why with you your""".split())


def _tok(s):
    out = []
    for w in re.findall(r"[a-z0-9]+", s.lower()):
        if w in STOP:
            continue
        for suf in ("ing", "es", "s"):  # a very small stemmer
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


def _hash_vec(tokens, dim=512):
    v = np.zeros(dim)
    for t in tokens:
        h = int.from_bytes(hashlib.blake2b(t.encode(), digest_size=4).digest(), "little")
        v[h % dim] += 1.0 if (h >> 16) & 1 else -1.0
    return np.sign(v) * np.sqrt(np.abs(v))


def search(query, k=5):
    ids = ["chunk-text", "bm25", "cosine-top-k", "reciprocal-rank-fusion"]
    prog = Progress()
    m, yours = parts(ids, prog)
    ch, bm, cs, rf = (m[i] for i in ids)
    _show_parts(ids, yours)
    chunks, owner = [], []
    for ex in all_exercises():
        text = re.sub(r"[#`*$]", " ", ex.read("problem.md") + "\n" + ex.read("notes.md"))
        head = f"{ex.title}. {ex.title}. {' '.join(ex.meta.get('tags', []))}. "
        for c in ch.chunk_text(text, 60, 15):
            chunks.append(head + c)
            owner.append(ex)
    toks = [_tok(c) for c in chunks]
    index = bm.BM25(toks)
    lex = np.argsort(-index.scores(_tok(query)), kind="stable")[:50].tolist()
    mat = np.stack([_hash_vec(t) for t in toks])
    vi, _ = cs.top_k_cosine(_hash_vec(_tok(query)), mat, 50)
    fused = rf.rrf([lex, [int(i) for i in vi]], k=60)
    print(T.rule(f"results for: {query}"))
    seen, shown = set(), 0
    for doc, score in fused:
        ex = owner[int(doc)]
        if ex.id in seen:
            continue
        seen.add(ex.id)
        head = f"{ex.title}. {ex.title}. {' '.join(ex.meta.get('tags', []))}. "
        snippet = " ".join(chunks[int(doc)][len(head):].split()[:28])
        print(f"  {T.bold(ex.title)}  {T.dim(ex.track + '/' + ex.id)}  {T.dim(f'rrf {score:.4f}')}")
        print(f"    {snippet}…\n")
        shown += 1
        if shown >= k:
            break
    print(T.dim(f"  {len(chunks)} chunks indexed with BM25 + hashed vectors, fused with RRF."))
