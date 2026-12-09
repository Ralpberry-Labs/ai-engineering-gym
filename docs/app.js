// AI Engineering Gym: browser app. Python runs locally in a Pyodide worker.
const $ = (s, el = document) => el.querySelector(s);
const app = $("#app");
const XPS = { easy: 10, medium: 25, hard: 50 };
const LEVELS = ["Tensor Tourist", "Gradient Apprentice", "Backprop Builder", "Loss Whisperer",
  "Attention Architect", "Model Mechanic", "Inference Engineer", "Agent Wrangler",
  "Alignment Adept", "Frontier Engineer"];
const REVIEW_DAYS = [1, 3, 7, 16, 35, 80];
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const todayISO = () => new Date().toISOString().slice(0, 10);
const addDays = (iso, n) => { const d = new Date(iso); d.setUTCDate(d.getUTCDate() + n); return d.toISOString().slice(0, 10); };

let CAT = null;          // catalog
const EX = new Map();    // id -> catalog item
const CACHE = new Map(); // id -> full payload

// ---------------------------------------------------------------- state
const S = JSON.parse(localStorage.getItem("aigym.v1") || '{"ex":{},"days":[]}');
const save = () => localStorage.setItem("aigym.v1", JSON.stringify(S));
const rec = (id) => (S.ex[id] ||= { attempts: 0, passed: false, hints: 0, reviews: 0 });
const passed = (id) => !!S.ex[id]?.passed;
const unlocked = (it) => (it.prereqs || []).every(passed);

function xpTotal() {
  let t = 0;
  for (const [id, e] of Object.entries(S.ex)) {
    const it = EX.get(id); if (!it || !e.passed) continue;
    t += Math.max(it.xp - 2 * (e.hints || 0), Math.floor(it.xp / 2)) + 5 * (e.reviews || 0);
  }
  return t;
}
function level(xp) {
  const n = Math.min(Math.floor(Math.sqrt(xp / 40)), LEVELS.length - 1);
  return { n: n + 1, name: LEVELS[n], lo: 40 * n * n, hi: 40 * (n + 1) ** 2 };
}
function streak() {
  const days = [...new Set(S.days)].sort();
  if (!days.length) return 0;
  const set = new Set(days);
  let d = todayISO();
  if (!set.has(d)) d = addDays(d, -1);
  let n = 0;
  while (set.has(d)) { n++; d = addDays(d, -1); }
  return n;
}
const dueList = () => Object.entries(S.ex).filter(([id, e]) => e.passed && e.due && e.due <= todayISO() && EX.has(id)).map(([id]) => EX.get(id));

function record(id, ok) {
  const e = rec(id);
  e.attempts++;
  const t = todayISO();
  if (!S.days.includes(t)) S.days.push(t);
  let ev = null;
  if (ok) {
    if (!e.passed) { e.passed = true; e.firstPass = t; e.level = 0; ev = "first"; }
    else if (e.inReview) { e.level = Math.min((e.level || 0) + 1, REVIEW_DAYS.length - 1); e.reviews = (e.reviews || 0) + 1; e.inReview = false; ev = "review"; }
    e.lastPass = t; e.due = addDays(t, REVIEW_DAYS[e.level || 0]);
  } else if (e.inReview) e.level = 0;
  save();
  return ev;
}

function nextUp() {
  const due = dueList(); if (due.length) return [due[0], "due for review"];
  for (const tr of CAT.tracks) for (const it of tr.exercises) if (!passed(it.id) && unlocked(it)) return [it, "next up"];
  return [null, ""];
}

// ---------------------------------------------------------------- markdown + math
function md(src) {
  const math = [];
  src = src.replace(/\$\$([\s\S]+?)\$\$/g, (_, m) => { math.push([m, true]); return `@@M${math.length - 1}@@`; })
           .replace(/(^|[^\\$])\$([^\n$]+?)\$/g, (_, p, m) => { math.push([m, false]); return `${p}@@M${math.length - 1}@@`; });
  let html = marked.parse(src);
  return html.replace(/@@M(\d+)@@/g, (_, i) => {
    const [m, block] = math[+i];
    try { return katex.renderToString(m, { displayMode: block, throwOnError: false }); } catch { return esc(m); }
  });
}

// ---------------------------------------------------------------- python worker
let worker, wid = 0; const pending = new Map();
function spawn() {
  worker = new Worker("worker.js");
  worker.onmessage = (e) => { const p = pending.get(e.data.id); if (p) { pending.delete(e.data.id); p(e.data); } };
}
spawn();
function py(msg, timeoutMs = 30000) {
  return new Promise((resolve) => {
    const id = ++wid;
    const timer = setTimeout(() => {
      pending.delete(id); worker.terminate(); spawn(); warm = py({ warmup: true }, 120000);
      resolve({ result: { results: [], passed: 0, total: 0, load_error: `timed out after ${timeoutMs / 1000}s: look for an infinite loop` } });
    }, timeoutMs);
    pending.set(id, (d) => { clearTimeout(timer); resolve(d); });
    worker.postMessage({ id, ...msg });
  });
}
let warm = py({ warmup: true }, 120000);

function diagnose(res, sigs, notes) {
  const failing = new Set(res.results.filter((r) => r.status !== "pass").map((r) => r.name));
  if (!failing.size || res.results.some((r) => r.status === "todo")) return null;
  let best = null, score = 0;
  for (const [m, sig] of Object.entries(sigs || {})) {
    const s = new Set(sig); if (!s.size) continue;
    const inter = [...failing].filter((x) => s.has(x)).length;
    const j = inter / new Set([...failing, ...s]).size;
    if (j > score) { best = m; score = j; }
  }
  return best && score >= 0.6 ? { mutant: best, note: notes[best] || "" } : null;
}

// ---------------------------------------------------------------- header
function renderStats() {
  const xp = xpTotal(), L = level(xp), done = Object.values(S.ex).filter((e) => e.passed).length;
  $("#stats").innerHTML = `
    <span class="pill" title="streak">🔥 <b>${streak()}</b><span class="hide-sm">day streak</span></span>
    <span class="pill hide-sm">✔ <b>${done}</b>/${CAT.total}</span>
    <a class="pill" href="#/progress" title="${L.name}">Lv <b>${L.n}</b> · <b>${xp}</b> XP</a>`;
}

// ---------------------------------------------------------------- search
function setupSearch() {
  const q = $("#q"), box = $("#qres");
  let sel = 0, hits = [];
  const all = CAT.tracks.flatMap((t) => t.exercises.map((e) => ({ ...e, trackTitle: t.title })));
  const show = () => {
    const s = q.value.trim().toLowerCase();
    if (!s) { box.hidden = true; return; }
    const words = s.split(/\s+/);
    hits = all.map((e) => {
      const hay = `${e.id} ${e.title} ${e.summary} ${(e.tags || []).join(" ")} ${e.track}`.toLowerCase();
      const sc = words.reduce((a, w) => a + (hay.includes(w) ? 1 + (e.title.toLowerCase().includes(w) ? 2 : 0) : -9), 0);
      return [sc, e];
    }).filter(([sc]) => sc > 0).sort((a, b) => b[0] - a[0]).slice(0, 8).map(([, e]) => e);
    sel = 0;
    box.innerHTML = hits.length ? hits.map((e, i) => `<a href="#/ex/${e.id}" class="${i === sel ? "sel" : ""}"><b>${esc(e.title)}</b> <span class="tag d-${e.difficulty}">${e.difficulty}</span><br><small>${esc(e.trackTitle)} · ${esc(e.summary)}</small></a>`).join("") : `<a><small>No match</small></a>`;
    box.hidden = false;
  };
  q.addEventListener("input", show);
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && hits[sel]) { location.hash = `#/ex/${hits[sel].id}`; q.value = ""; box.hidden = true; q.blur(); }
    if (e.key === "Escape") { q.value = ""; box.hidden = true; q.blur(); }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { sel = (sel + (e.key === "ArrowDown" ? 1 : -1) + hits.length) % hits.length; [...box.children].forEach((a, i) => a.classList.toggle("sel", i === sel)); e.preventDefault(); }
  });
  box.addEventListener("click", () => { q.value = ""; box.hidden = true; });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !/INPUT|TEXTAREA/.test(document.activeElement.tagName) && !document.activeElement.closest(".cm-editor")) { e.preventDefault(); q.focus(); }
  });
}

// ---------------------------------------------------------------- views
function trackProgress(tr) { const k = tr.exercises.filter((e) => passed(e.id)).length; return [k, tr.exercises.length]; }

function viewHome() {
  const xp = xpTotal(), L = level(xp), [nx, why] = nextUp();
  const done = Object.values(S.ex).filter((e) => e.passed).length;
  const mins = CAT.tracks.flatMap((t) => t.exercises).reduce((a, e) => a + e.minutes, 0);
  app.innerHTML = `
  <section class="hero">
    <div>
      <h1>Build AI systems <em>from scratch</em>.<br>Get told exactly what you got wrong.</h1>
      <p>${CAT.total} hands-on exercises, from softmax and backprop to attention, RAG, agents and RLHF.
      Write real code in your browser. Instant checks run locally, and when you hit a classic bug, the gym names it.</p>
      <div class="cta">
        ${nx ? `<a class="btn primary" href="#/ex/${nx.id}">${done ? "Continue" : "Start"}: ${esc(nx.title)} →</a>` : `<span class="btn">All done. Legend.</span>`}
        <a class="btn" href="#/progress">Your progress</a>
        <a class="btn" href="https://github.com/Ralpberry-Labs/ai-engineering-gym" target="_blank" rel="noopener">★ GitHub</a>
      </div>
    </div>
    <div class="card kpis">
      <div class="kpi lvl"><div class="l">Level ${L.n}</div><div class="n">${L.name}</div>
        <div class="prog"><i style="width:${(100 * (xp - L.lo)) / (L.hi - L.lo)}%"></i></div>
        <div class="l" style="margin-top:6px">${xp} / ${L.hi} XP</div></div>
      <div class="kpi"><div class="n">${done}<span class="l"> / ${CAT.total}</span></div><div class="l">exercises passed</div></div>
      <div class="kpi"><div class="n">🔥 ${streak()}</div><div class="l">day streak</div></div>
      <div class="kpi"><div class="n">${dueList().length}</div><div class="l">spaced reviews due</div></div>
      <div class="kpi"><div class="n">${Math.round(mins / 60)}h</div><div class="l">of practice inside</div></div>
    </div>
  </section>
  <h2 class="sec">Tracks</h2>
  <div class="tracks">${CAT.tracks.map((tr) => { const [k, n] = trackProgress(tr); return `
    <a class="card track" href="#/track/${tr.id}">
      <div class="ic">${tr.icon}</div><h3>${esc(tr.title)}</h3><p>${esc(tr.blurb)}</p>
      <div class="prog"><i style="width:${n ? (100 * k) / n : 0}%"></i></div>
      <div class="meta" style="margin-top:8px"><span>${k}/${n} passed</span><span>${tr.exercises.reduce((a, e) => a + e.minutes, 0)} min</span></div>
    </a>`; }).join("")}</div>
  <h2 class="sec">Why this gym is different</h2>
  <div class="features">
    ${[["◆ Bug diagnosis", "Every exercise ships with known-wrong solutions. If your failures match one, the gym tells you the exact mistake."],
       ["⚡ Runs in your browser", "Python + NumPy run locally through WebAssembly. No install, no server, no account."],
       ["↻ Spaced review", "Passed exercises come back 1, 3, 7, 16, 35 and 80 days later. You rebuild them from blank, so they stick."],
       ["🏗 Capstones from your code", "Train a neural net and run a hybrid search engine built from the pieces you wrote."],
       ["⌨ CLI with watch mode", "pip install it, write in your own editor, and get re-checked every time you save."],
       ["🧑‍🏫 AI tutor (optional)", "A Socratic hint about your own failing code. It never hands you the answer."],
       ["⏱ Mock interviews", "Random timed problems, no hints, like a real ML/AI engineering interview."],
       ["🧪 Proven checks", "Every exercise is validated: the solution passes, the starter fails and every known bug is caught."]]
      .map(([h, p]) => `<div class="card feature"><h4>${h}</h4><p>${p}</p></div>`).join("")}
  </div>
  <h2 class="sec">Or use the terminal</h2>
  <div class="term">$ pip install git+https://github.com/Ralpberry-Labs/ai-engineering-gym
$ aigym start stable-softmax
$ aigym check --watch
<span class="d">── Stable softmax and log-softmax ──────────────────────</span>
  <span class="g">✔</span> matches the textbook formula on a small vector
  <span class="y">✘</span> works along axis 0, axis 1 and negative axes
      <span class="y">softmax(axis=0): off by up to 0.981 at index (0, 2, 1)</span>
  <span class="v">◆ diagnosis</span>  this failure pattern matches a classic bug:
    Always normalizes over axis 0 instead of the axis that was asked for.</div>
  <div class="footer">AI Engineering Gym v${CAT.version} · progress is saved in this browser · <a href="#" id="exp">export</a> · <a href="#" id="imp">import</a></div>`;
  $("#exp").onclick = (e) => { e.preventDefault(); const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(S)], { type: "application/json" })); a.download = "aigym-progress.json"; a.click(); };
  $("#imp").onclick = (e) => { e.preventDefault(); const i = document.createElement("input"); i.type = "file"; i.accept = ".json"; i.onchange = async () => { try { Object.assign(S, JSON.parse(await i.files[0].text())); save(); route(); toast("Progress imported"); } catch { toast("That file is not a progress export"); } }; i.click(); };
}

function viewTrack(id) {
  const tr = CAT.tracks.find((t) => t.id === id);
  if (!tr) return viewHome();
  const [k, n] = trackProgress(tr);
  app.innerHTML = `<div class="crumbs"><a href="#/">Home</a> / ${esc(tr.title)}</div>
  <h1 style="margin:0 0 4px">${tr.icon} ${esc(tr.title)}</h1><p style="color:var(--mute);margin:0 0 10px">${esc(tr.blurb)}</p>
  <div class="prog" style="max-width:420px;margin-bottom:20px"><i style="width:${(100 * k) / n}%"></i></div>
  <div class="list">${tr.exercises.map((e, i) => {
    const r = S.ex[e.id], st = r?.passed ? `<span class="st done">✔</span>` : r?.attempts ? `<span class="st wip">◐</span>` : `<span class="st">${i + 1}</span>`;
    const lock = unlocked(e) ? "" : " locked";
    return `<a class="card row${lock}" href="#/ex/${e.id}">${st}<div><div class="t">${esc(e.title)} <span class="tag d-${e.difficulty}">${e.difficulty}</span>${lock ? `<span class="tag">needs ${e.prereqs.filter((p) => !passed(p)).join(", ")}</span>` : ""}</div><div class="s">${esc(e.summary)}</div></div><div class="s">${e.minutes} min · ${e.xp} XP</div></a>`;
  }).join("")}</div>`;
}

function viewProgress() {
  const xp = xpTotal(), L = level(xp);
  const days = new Set(S.days);
  const cells = [];
  const end = new Date(todayISO());
  const start = new Date(end); start.setUTCDate(end.getUTCDate() - ((end.getUTCDay() + 6) % 7) - 7 * 25);
  for (let d = new Date(start); d <= end; d.setUTCDate(d.getUTCDate() + 1)) cells.push(`<i class="${days.has(d.toISOString().slice(0, 10)) ? "on" : ""}" title="${d.toISOString().slice(0, 10)}"></i>`);
  const due = dueList();
  app.innerHTML = `<div class="crumbs"><a href="#/">Home</a> / Progress</div>
  <h1 style="margin:0 0 16px">Level ${L.n} · ${L.name}</h1>
  <div class="card" style="max-width:640px"><div class="prog"><i style="width:${(100 * (xp - L.lo)) / (L.hi - L.lo)}%"></i></div><p style="color:var(--mute)">${xp} XP · ${L.hi - xp} XP to level ${L.n + 1} · 🔥 ${streak()}-day streak</p>
  <div class="heat">${cells.join("")}</div></div>
  <h2 class="sec">Tracks</h2>
  <div class="list">${CAT.tracks.map((tr) => { const [k, n] = trackProgress(tr); return `<a class="card row" href="#/track/${tr.id}"><span>${tr.icon}</span><div><div class="t">${esc(tr.title)}</div><div class="prog"><i style="width:${(100 * k) / n}%"></i></div></div><div class="s">${k}/${n}</div></a>`; }).join("")}</div>
  <h2 class="sec">Spaced review</h2>
  ${due.length ? `<div class="list">${due.map((e) => `<a class="card row" href="#/ex/${e.id}?review"><span>↻</span><div class="t">${esc(e.title)}</div><div class="s">rebuild from blank</div></a>`).join("")}</div>` : `<p style="color:var(--mute)">Nothing due. Passed exercises come back 1, 3, 7, 16, 35 and 80 days later.</p>`}`;
}

// ---------------------------------------------------------------- editor
let CM = null;
async function loadCM() {
  if (CM !== null) return CM;
  try {
    const [{ EditorView, basicSetup }, { python }, { oneDark }, { keymap }, { indentWithTab }] = await Promise.all([
      import("codemirror"), import("@codemirror/lang-python"), import("@codemirror/theme-one-dark"),
      import("@codemirror/view"), import("@codemirror/commands")]);
    CM = { EditorView, basicSetup, python, oneDark, keymap, indentWithTab };
  } catch (e) { console.warn("CodeMirror unavailable, using a plain editor", e); CM = false; }
  return CM;
}

function makeEditor(host, doc, onChange, onRun) {
  if (CM) {
    const { EditorView, basicSetup, python, oneDark, keymap, indentWithTab } = CM;
    const view = new EditorView({
      doc, parent: host,
      extensions: [keymap.of([{ key: "Mod-Enter", run: () => { onRun(); return true; } }, indentWithTab]), basicSetup, python(), oneDark,
        EditorView.updateListener.of((u) => u.docChanged && onChange(u.state.doc.toString())),
        EditorView.theme({ "&": { height: "100%", fontSize: "13px" }, ".cm-scroller": { fontFamily: "var(--mono)" } })],
    });
    return { get: () => view.state.doc.toString(), set: (s) => view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: s } }) };
  }
  const ta = document.createElement("textarea");
  ta.value = doc; ta.spellcheck = false; host.appendChild(ta);
  ta.addEventListener("input", () => onChange(ta.value));
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Tab") { e.preventDefault(); const s = ta.selectionStart; ta.setRangeText("    ", s, ta.selectionEnd, "end"); onChange(ta.value); }
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); onRun(); }
  });
  return { get: () => ta.value, set: (s) => { ta.value = s; onChange(s); } };
}

// ---------------------------------------------------------------- exercise view
async function getEx(id) {
  if (!CACHE.has(id)) CACHE.set(id, await (await fetch(`data/ex/${id}.json`)).json());
  return CACHE.get(id);
}

async function viewExercise(id, query) {
  const it = EX.get(id);
  if (!it) return viewHome();
  app.innerHTML = `<div class="loading">Loading ${esc(it.title)}…</div>`;
  const [ex] = await Promise.all([getEx(id), loadCM()]);
  const tr = CAT.tracks.find((t) => t.id === it.track);
  const key = `aigym.code.${id}`;
  if (query === "review" && passed(id)) { rec(id).inReview = true; save(); localStorage.setItem(key, ex.starter); }
  const r = rec(id);
  const idx = tr.exercises.findIndex((e) => e.id === id);
  const prev = tr.exercises[idx - 1], next = tr.exercises[idx + 1];
  app.innerHTML = `
  <div class="crumbs"><a href="#/">Home</a> / <a href="#/track/${tr.id}">${esc(tr.title)}</a> / ${esc(it.title)}
    ${r.inReview ? ` · <b style="color:var(--warn)">review: rebuild it from memory</b>` : ""}</div>
  <div class="ex">
    <section class="pane">
      <div class="tabs" id="tabs">
        <button data-t="problem" class="on">Problem</button><button data-t="hints">Hints (${ex.hints.length})</button>
        <button data-t="notes">Why it matters</button><button data-t="solution">Solution</button>
      </div>
      <div class="scroll md" id="left"></div>
    </section>
    <section class="pane">
      <div class="exhead">
        <span class="title">${esc(it.title)} <span class="tag d-${it.difficulty}">${it.difficulty}</span> <span class="tag">${it.xp} XP</span></span>
        ${prev ? `<a class="btn small" href="#/ex/${prev.id}" title="previous">←</a>` : ""}
        ${next ? `<a class="btn small" href="#/ex/${next.id}" title="next">→</a>` : ""}
        <button class="btn small" id="reset" title="Reset to starter">Reset</button>
        <button class="btn small primary" id="run">Run checks <kbd>⌘↵</kbd></button>
      </div>
      <div class="editor" id="ed"></div>
      <div class="results" id="out"><span style="color:var(--mute)">Write your code, then <b>Run checks</b>. Python loads once (about 5 s), then each run is instant.</span></div>
    </section>
  </div>`;

  const left = $("#left");
  const tabs = {
    problem: () => md(ex.problem) + (it.prereqs?.length ? `<p style="color:var(--mute)">Builds on: ${it.prereqs.map((p) => `<a href="#/ex/${p}">${p}</a>`).join(", ")}</p>` : ""),
    hints: () => {
      const shown = Math.max(rec(id).hints, 0);
      return ex.hints.slice(0, shown).map((h, i) => `<div class="hint"><b>Hint ${i + 1}</b>${md(h)}</div>`).join("") +
        (shown < ex.hints.length ? `<p><button class="btn" id="more">${shown ? "Next hint" : "Show a hint"}</button> <span style="color:var(--mute);font-size:13px">each hint costs 2 XP on this exercise</span></p>` : `<p style="color:var(--mute)">That's every hint.</p>`);
    },
    notes: () => (passed(id) ? md(ex.notes) : `<div class="lockmsg">🔒 Pass every check to unlock why this matters in production.</div>`),
    solution: () => (passed(id) ? md("```python\n" + ex.solution + "\n```") : `<div class="lockmsg">🔒 The reference solution unlocks after you pass.<br><br><button class="btn small" id="peek">Peek anyway</button></div>`),
  };
  const show = (t) => {
    [...$("#tabs").children].forEach((b) => b.classList.toggle("on", b.dataset.t === t));
    left.innerHTML = tabs[t]();
    $("#more")?.addEventListener("click", () => { rec(id).hints++; save(); renderStats(); show("hints"); });
    $("#peek")?.addEventListener("click", () => { left.innerHTML = md("```python\n" + ex.solution + "\n```"); });
  };
  $("#tabs").onclick = (e) => e.target.dataset.t && show(e.target.dataset.t);
  show("problem");

  const ed = makeEditor($("#ed"), localStorage.getItem(key) ?? ex.starter, (s) => localStorage.setItem(key, s), () => run());
  $("#reset").onclick = () => { if (confirm("Replace your code with the starter?")) ed.set(ex.starter); };
  $("#run").onclick = () => run();

  async function run() {
    const out = $("#out"), btn = $("#run");
    btn.disabled = true; btn.textContent = "Running…";
    out.innerHTML = `<span style="color:var(--mute)">${warm ? "Starting Python + NumPy (first run only)…" : "Running…"}</span>`;
    await warm; warm = null;
    const d = await py({ solution: ed.get(), tests: ex.tests, support: ex.support }, (ex.meta.time_limit_s || 10) * 3000);
    btn.disabled = false; btn.innerHTML = "Run checks <kbd>⌘↵</kbd>";
    if (d.error) { out.innerHTML = `<div class="res error"><span class="i err">!</span><div>Python crashed<div class="msg">${esc(d.error)}</div></div></div>`; return; }
    const res = d.result;
    const ok = res.total > 0 && res.passed === res.total && !res.load_error;
    const wasPassed = passed(id);
    const ev = record(id, ok);
    renderStats();
    if (res.load_error) {
      out.innerHTML = `<div class="res error"><span class="i err">!</span><div><b>Your code did not load</b><div class="msg">${esc(res.load_error)}</div></div></div>`;
      return;
    }
    const icon = { pass: '<span class="ok">✔</span>', fail: '<span class="bad">✘</span>', todo: '<span class="todo">○</span>', error: '<span class="err">!</span>' };
    let html = res.results.map((r) => `<div class="res ${r.status}"><span class="i">${icon[r.status]}</span><div>${esc(r.title)}${r.status === "fail" || r.status === "error" ? `<div class="msg">${esc(r.message)}</div>` : ""}</div></div>`).join("");
    html += `<div class="passbar"><div class="prog"><i style="width:${(100 * res.passed) / res.total}%"></i></div><b>${res.passed}/${res.total}</b></div>`;
    if (res.stdout?.trim()) html += `<details style="margin-top:8px"><summary style="color:var(--mute)">your prints</summary><pre class="msg" style="margin-left:0">${esc(res.stdout)}</pre></details>`;
    if (!ok) {
      const dg = diagnose(res, ex.signatures, ex.meta.mutants || {});
      if (dg) html += `<div class="diag"><b>◆ Diagnosis:</b> your failures match a classic bug.<br>${esc(dg.note)}</div>`;
      else if (res.results.some((r) => r.status === "todo")) html += `<p style="color:var(--mute);font-size:13px">Some functions still raise NotImplementedError.</p>`;
    } else {
      const msg = ev === "first" ? "★ Passed! Notes and solution unlocked." : ev === "review" ? "★ Review passed. See you in a few days." : "✔ Still passing.";
      html += `<p style="margin-top:10px"><b class="ok">${msg}</b> ${next ? `<a class="btn small" href="#/ex/${next.id}">Next: ${esc(next.title)} →</a>` : ""}</p>`;
      if (!wasPassed || ev === "review") { confetti(); toast(`+${it.xp} XP · ${esc(it.title)}`); }
    }
    out.innerHTML = html;
  }
}

// ---------------------------------------------------------------- fx
function toast(s) { const t = $("#toast"); t.innerHTML = s; t.hidden = false; clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 2600); }
function confetti() {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const c = $("#confetti"), x = c.getContext("2d"); c.width = innerWidth; c.height = innerHeight;
  const cols = ["#34d399", "#22d3ee", "#fbbf24", "#c084fc", "#f87171"];
  const ps = Array.from({ length: 140 }, () => ({ x: innerWidth / 2, y: innerHeight / 3, vx: (Math.random() - 0.5) * 16, vy: Math.random() * -14 - 4, s: 4 + Math.random() * 5, c: cols[(Math.random() * 5) | 0], r: Math.random() * 6 }));
  let f = 0;
  (function tick() {
    x.clearRect(0, 0, c.width, c.height);
    for (const p of ps) { p.vy += 0.45; p.x += p.vx; p.y += p.vy; p.r += 0.2; x.fillStyle = p.c; x.save(); x.translate(p.x, p.y); x.rotate(p.r); x.fillRect(-p.s / 2, -p.s / 2, p.s, p.s * 0.6); x.restore(); }
    if (++f < 110) requestAnimationFrame(tick); else x.clearRect(0, 0, c.width, c.height);
  })();
}

// ---------------------------------------------------------------- router
function route() {
  const h = location.hash.slice(1) || "/";
  const [path, query] = h.split("?");
  const parts = path.split("/").filter(Boolean);
  renderStats();
  window.scrollTo(0, 0);
  if (parts[0] === "track") return viewTrack(parts[1]);
  if (parts[0] === "ex") return viewExercise(parts[1], query);
  if (parts[0] === "progress") return viewProgress();
  return viewHome();
}

(async () => {
  CAT = await (await fetch("data/catalog.json")).json();
  for (const t of CAT.tracks) for (const e of t.exercises) EX.set(e.id, e);
  setupSearch();
  addEventListener("hashchange", route);
  route();
  window.__aigym = { S, EX, CAT, py, diagnose };
})();
