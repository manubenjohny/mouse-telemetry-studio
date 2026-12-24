'use strict';
// Mouse Telemetry Studio - viewer and annotation front end.
// The server sends about one (min,max) pair per screen pixel for any zoom
// level; this file draws it, handles input, and manages marks.

// The five marks the measurements are built from are shown by default (main: true). Which waves
// are shown is chosen with the checkboxes in the "Waves shown" menu and remembered.
const LABELS = [
  { id: 'Pon', tag: 'P', key: 'P', name: 'P start', main: true, color: '#6aa5ff' },
  { id: 'Q', tag: 'Q', key: 'Q', name: 'QRS start', main: true, color: '#ffa64d' },
  { id: 'R', tag: 'R', key: 'R', name: 'R peak', main: true, color: '#ff5370' },
  { id: 'J', tag: 'Send', key: 'S', name: 'QRS end (end of S)', main: true, color: '#c58cff' },
  { id: 'Toff', tag: 'Tend', key: 'T', name: 'T end', main: true, color: '#4bd37b' },
  { id: 'P', tag: 'Ppk', key: 'Shift+P', name: 'P peak', main: false, color: '#9fb3c8' },
  { id: 'S', tag: 'Spk', key: 'Shift+S', name: 'S peak', main: false, color: '#c9b36b' },
  { id: 'T', tag: 'Tpk', key: 'Shift+T', name: 'T peak', main: false, color: '#8fbf9f' },
];
const MAIN = new Set(LABELS.filter(l => l.main).map(l => l.id));
const TAG = Object.fromEntries(LABELS.map(l => [l.id, l.tag]));
const THEMES = {
  light: { iso: '#9aa4b0', grid: '#e3e8ee', dim: '#57606a', line: '#c9d1d9', accent: '#0a7f6b', accentFill: 'rgba(10,127,107,0.14)',
    cursor: 'rgba(0,0,0,0.45)', ovTrace: '#8c98a6', trace: ['#17202b', '#b8560a', '#1f5fc4', '#7b3fb5', '#2a7d3c'],
    // blue, orange, red, purple, green for the five main marks; muted tones for the optional ones
    marks: { Pon: '#1257e0', Q: '#e06c00', R: '#d7263d', J: '#8a2be2', Toff: '#0b8f3c', P: '#6b7f95', S: '#8a7a3a', T: '#5f8f70' } },
  dark: { iso: '#5b6877', grid: '#16202b', dim: '#7d8b9a', line: '#1f2a37', accent: '#36d6b0', accentFill: 'rgba(54,214,176,0.15)',
    cursor: 'rgba(255,255,255,0.35)', ovTrace: '#4a5a6b', trace: ['#c9d6e2', '#f0a35e', '#8fb8ff', '#d9a6ff', '#9be29b'],
    marks: Object.fromEntries(LABELS.map(l => [l.id, l.color])) },
};
let TH = THEMES.light, COLOR = TH.marks;
function setTheme(name) {
  if (!THEMES[name]) name = 'light';
  TH = THEMES[name]; COLOR = TH.marks;
  document.documentElement.dataset.theme = name;
  try { localStorage.setItem('theme', name); } catch (e) { /* private mode */ }
  for (const b of document.querySelectorAll('#labels button[data-label]')) {
    b.style.borderColor = COLOR[b.dataset.label]; b.style.color = COLOR[b.dataset.label];
  }
  for (const sw of document.querySelectorAll('#waveList .sw')) sw.style.background = COLOR[sw.dataset.label];
  if (!document.getElementById('panel').hidden) renderPanel();
  if (!document.getElementById('trend').hidden) drawTrend();
  invalidate();
}
const AXIS_H = 22, REPLACE_WIN = 0.012, MIN_SPAN = 0.02;

const $ = id => document.getElementById(id);
const plot = $('plot'), ctx = plot.getContext('2d');
const ov = $('overview'), octx = ov.getContext('2d');

const S = {
  recs: [], rec: null, gen: 0,
  view: { t0: 0, t1: 1 },
  ch: [],                 // per channel: cache + y range
  active: 0,
  marks: { a: 0, b: -1, count: 0, list: [], busy: false },
  cursorT: 0, cursorY: 0, hover: false,
  caliper: null, pops: [], undo: [], idMap: new Map(),
  session: 0, W: 100, H: 100, overview: null, dirty: false, selMode: false, hrStrip: null,
};

// ---------- helpers ----------
async function api(path, opts = {}) {
  const o = { method: opts.method || 'GET' };
  if (opts.json !== undefined) { o.method = opts.method || 'POST'; o.body = JSON.stringify(opts.json); o.headers = { 'Content-Type': 'application/json' }; }
  if (opts.body !== undefined) { o.method = 'POST'; o.body = opts.body; }
  const r = await fetch(path, o);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).error || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  return opts.raw ? r : r.json();
}
let toastTimer;
function toast(msg, err) {
  const t = $('toast');
  t.textContent = msg; t.className = 'show' + (err ? ' err' : '');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.className = ''; }, err ? 5000 : 2200);
}
const fail = e => toast(e.message || String(e), true);
function fmtTime(t, span) {
  const h = Math.floor(t / 3600), m = Math.floor(t % 3600 / 60), s = t % 60;
  const dec = span < 2 ? 3 : span < 120 ? 2 : span < 3600 ? 1 : 0;
  const ss = s.toFixed(dec).padStart(dec ? dec + 3 : 2, '0');
  return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + ss;
}
const shownSrc = () => ['Manual', 'Auto', 'Ponemah'].filter(s => $('src' + s).checked).map(s => s.toLowerCase()).join(',');
const srcParam = () => 'sources=' + shownSrc();
// noisy stretches: shaded, and left out of the numbers (one switch, under More)
const NOISE = { on: true };
try { NOISE.on = localStorage.getItem('skipNoise') !== '0'; } catch (e) { /* private mode */ }
const skipQ = () => NOISE.on ? '&skip=1' : '';
const esc = t => String(t).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const ROW = { Pon: 0, Q: 1, R: 0, J: 1, Toff: 0, P: 2, S: 2, T: 2 };
const WAVES = new Set(MAIN);            // which wave marks are shown
try { const w = JSON.parse(localStorage.getItem('waves') || 'null'); if (Array.isArray(w)) { WAVES.clear(); w.filter(k => TAG[k]).forEach(k => WAVES.add(k)); } } catch (e) { /* use the default */ }
const dur = () => S.rec ? S.rec.duration : 1;
const span = () => S.view.t1 - S.view.t0;
const tToX = t => (t - S.view.t0) / span() * S.W;
const xToT = x => S.view.t0 + x / S.W * span();
function invalidate() { if (!S.dirty) { S.dirty = true; requestAnimationFrame(draw); } }

// ---------- view ----------
function setView(t0, t1) {
  const d = dur();
  let sp = Math.min(Math.max(t1 - t0, Math.min(MIN_SPAN, d)), d);
  let c = (t0 + t1) / 2;
  t0 = c - sp / 2;
  if (t0 < 0) t0 = 0;
  if (t0 + sp > d) t0 = d - sp;
  S.view.t0 = t0; S.view.t1 = t0 + sp; loadWinHr();
  S.cursorT = Math.min(Math.max(S.cursorT, 0), d);
  ensureData(); invalidate(); panelViewChanged();
}
function zoom(f, at) {
  if (at === undefined) at = S.hover ? S.cursorT : (S.view.t0 + S.view.t1) / 2;
  setView(at - (at - S.view.t0) * f, at + (S.view.t1 - at) * f);
}
// Show n whole beats around the middle of the screen, using the beat length measured from the R marks there.
async function zoomBeats(n) {
  if (!S.rec) return;
  const c = (S.view.t0 + S.view.t1) / 2;
  let rr = 0, r0 = c;
  try {
    const r = await api(`/api/rec/${S.rec.id}/marks?t0=${c - 3}&t1=${c + 3}&limit=6000&${srcParam()}`);
    const R = [];
    for (const m of r.marks || []) if (m.label === 'R' && (!R.length || m.t - R[R.length - 1] > 0.015)) R.push(m.t);
    const d = [];
    for (let i = 1; i < R.length; i++) { const x = R[i] - R[i - 1]; if (x > 0.04 && x < 0.5) d.push(x); }
    if (d.length) { d.sort((a, b) => a - b); rr = d[d.length >> 1]; r0 = R.reduce((a, b) => Math.abs(b - c) < Math.abs(a - c) ? b : a); }
  } catch (e) { /* fall back below */ }
  if (!rr) { rr = 0.11; toast('No beats are marked here, so this uses a typical mouse beat (110 ms). Run Auto-mark for exact beats.'); }
  const t0 = r0 - rr * (0.5 + Math.floor((n - 1) / 2));     // start half a beat before an R peak so whole beats show
  S.cursorT = r0; setView(t0, t0 + n * rr);
}
const pan = frac => { const d = span() * frac; setView(S.view.t0 + d, S.view.t1 + d); };
function centerOn(t, sp) { sp = sp || span(); S.cursorT = t; setView(t - sp / 2, t + sp / 2); }

// ---------- data ----------
// Slow channels (temperature, activity: about one value a second) are shown as thin strips with their
// own, wider time window, because a second of them is a flat line.
const SLOW_SPAN = 600, SLOW_H = 44;
const isSlow = i => S.rec && i !== S.active && S.rec.channels[i].fs <= 10;
function chView(i) {
  if (!isSlow(i)) return S.view;
  return { t0: 0, t1: dur() };          // the whole recording, the same time axis as the heart-rate strip at the top
}
function needs(c, i) {
  if (isSlow(i) && !$('showSlow').checked) return false;
  if (!c.data) return true;
  const v = chView(i), eps = 1e-9;
  if (v.t0 < c.a - eps || v.t1 > c.b + eps) return true;
  const sp = v.t1 - v.t0;
  if (sp > c.span * 2) return true;
  return c.kind !== 'raw' && sp < c.span * 0.5;
}
async function loadCh(i) {
  const c = S.ch[i];
  if (c.busy || !needs(c, i)) return;
  c.busy = true;
  const gen = S.gen, v = chView(i), sp = v.t1 - v.t0;
  const a = Math.max(0, v.t0 - sp), b = Math.min(dur(), v.t1 + sp);
  const px = Math.round(S.W * (b - a) / sp);
  try {
    const cl = i === S.active && $('cleanSel').value ? '&clean=' + $('cleanSel').value : '';   // only the channel being marked is cleaned
    const r = await api(`/api/rec/${S.rec.id}/data?ch=${i}&t0=${a}&t1=${b}&px=${px}${cl}`, { raw: true });
    const buf = await r.arrayBuffer();
    if (gen !== S.gen) return;
    Object.assign(c, { data: new Float32Array(buf), kind: r.headers.get('X-Kind'),
      t0: +r.headers.get('X-T0'), dt: +r.headers.get('X-Dt'), a, b, span: sp, clean: r.headers.get('X-Clean') || '' });
    c.scaled = c.scaled && c.cleanWas === c.clean; c.cleanWas = c.clean;
    invalidate();
  } catch (e) { fail(e); } finally {
    c.busy = false;
    if (gen === S.gen && needs(c, i)) loadCh(i);
  }
}
async function loadMarks(force) {
  const m = S.marks, v = S.view;
  if (!S.rec || m.busy) { if (force) m.stale = true; return; }
  if (!force && !m.stale && v.t0 >= m.a && v.t1 <= m.b && (m.list || span() > m.span * 0.5)) return;
  m.busy = true; m.stale = false;
  const gen = S.gen, sp = span();
  const a = v.t0 - sp / 2, b = v.t1 + sp / 2;
  try {
    const r = await api(`/api/rec/${S.rec.id}/marks?t0=${a}&t1=${b}&limit=6000&${srcParam()}`);
    if (gen !== S.gen) return;
    // J-wave marks from earlier versions are no longer shown
    Object.assign(m, { a, b, span: sp, count: r.count, list: r.marks && r.marks.filter(k => WAVES.has(k.label)) });
    invalidate();
  } catch (e) { fail(e); } finally {
    m.busy = false;
    if (gen === S.gen) loadMarks();
  }
}
function ensureData() {
  if (!S.rec) return;
  S.ch.forEach((_, i) => loadCh(i));
  loadMarks();
}
async function loadOverview() {
  if (!S.rec) return;
  const gen = S.gen, w = Math.max(200, Math.round(ov.clientWidth));
  const r = await api(`/api/rec/${S.rec.id}/data?ch=${S.active}&t0=0&t1=${dur()}&px=${w}`, { raw: true });
  const buf = await r.arrayBuffer();
  if (gen !== S.gen) return;
  S.overview = { data: new Float32Array(buf), kind: r.headers.get('X-Kind'), t0: +r.headers.get('X-T0'), dt: +r.headers.get('X-Dt') };
  invalidate();
}
let statsTimer;
function refreshStats() {           // marks changed: anything calculated from them is now out of date
  S.stats = null;
  clearTimeout(statsTimer);
  if ($('panel').hidden) return;
  if (PANEL.range === 'view') { panelStatus('busy', 'Marks changed. Recalculating ...'); statsTimer = setTimeout(renderPanel, 250); }
  else {                               // whole recording: slow, so only when asked for
    const el = $('panelStatus');
    if (el) { el.className = 'status busy'; el.innerHTML = '<i style="animation:none"></i><span>Marks changed since these numbers were calculated.</span><button id="panelRedo">Recalculate</button>'; $('panelRedo').onclick = renderPanel; }
  }
}
// heart rate over the whole recording, drawn in the strip at the top
async function loadHrStrip() {
  if (!S.rec) return;
  const gen = S.gen, bin = Math.max(10, Math.ceil(dur() / 300 / 10) * 10);
  try {
    const d = await api(`/api/rec/${S.rec.id}/trend?bin=${bin}${skipQ()}`);
    if (gen !== S.gen) return;
    S.hrStrip = d.HR_bpm.filter(v => v !== null).length > 1 ? d : null;
    invalidate();
  } catch (e) { /* the strip falls back to the signal overview */ }
}

async function loadQuality() {
  if (!S.rec) return;
  const gen = S.gen;
  try { const q = await api(`/api/rec/${S.rec.id}/quality`); if (gen !== S.gen) return; S.quality = q; invalidate(); } catch (e) { /* no shading then */ }
}

// ---------- background analysis: progress of the recordings being analysed ----------
const JOBS = { map: {}, timer: 0 };
const jobActive = j => j && (j.state === 'queued' || j.state === 'running');
async function pollJobs() {
  clearTimeout(JOBS.timer);
  let jobs;
  try { jobs = await api('/api/jobs'); } catch (e) { JOBS.timer = setTimeout(pollJobs, 5000); return; }
  const was = JOBS.map; JOBS.map = jobs;
  for (const [id, j] of Object.entries(jobs)) if (!jobActive(j) && jobActive(was[id])) jobFinished(id, j);
  renderJobs();
  if (Object.values(jobs).some(jobActive)) JOBS.timer = setTimeout(pollJobs, 2000);
}
function jobFinished(id, j) {
  const r = S.recs.find(q => q.id === id), nm = r ? r.name : 'The recording';
  toast(j.state === 'done' ? `${nm} is analysed and ready` : `Analysis of ${nm} stopped: ${j.label}`, j.state !== 'done');
  if (S.rec && S.rec.id === id) {
    loadMarks(true); S.stats = null; loadHrStrip(); S.quality = null; loadQuality(); S.winHr = null; loadWinHr();
    if (!$('panel').hidden) renderPanel();
    if (!$('evPanel').hidden) loadEvents();
  }
  if (!$('lib').hidden) loadLib();
}
const jobText = j => j.state === 'queued' ? 'Waiting for its turn' : `Step ${j.step} of ${j.steps}: ${j.label}`;
function renderJobs() {
  const act = Object.values(JOBS.map).filter(jobActive), pill = $('jobPill');
  if (!act.length) pill.hidden = true;
  else {
    const j = act.find(x => x.state === 'running') || act[0], r = S.recs.find(q => q.id === j.rec), pc = Math.round(j.frac * 100);
    pill.hidden = false; pill.title = jobText(j) + '. It runs in the background: you can keep working.';
    pill.innerHTML = `<i style="width:${pc}%"></i><span>Analysing ${esc(r ? r.name : '')}: ${pc}%${act.length > 1 ? ` (+${act.length - 1} waiting)` : ''}</span>`;
  }
  for (const el of document.querySelectorAll('[data-job]')) {
    const j = JOBS.map[el.dataset.job];
    el.innerHTML = jobActive(j) ? `<div class="bar"><i style="width:${Math.round(j.frac * 100)}%"></i></div><span class="dim">${esc(jobText(j))}</span>`
      : j && j.state === 'error' ? `<span class="errt">Analysis stopped: ${esc(j.label)}</span>` : '';
    const b = document.querySelector(`button[data-ana="${el.dataset.job}"]`); if (b) b.disabled = jobActive(j);
  }
}
function openReport(id) {
  window.open(`report.html?rec=${id}&on=${encodeURIComponent(LC.on)}&off=${encodeURIComponent(LC.off)}&skip=${NOISE.on ? 1 : 0}`, '_blank');
}

// ---------- projects: a project holds experiments; choosing one hides everything else ----------
const PROJ = { cur: localStorage.getItem('project') || '', extra: JSON.parse(localStorage.getItem('projects') || '[]') };   // '' = all projects
function projNames() {
  return [...new Set([...S.recs.map(r => r.project || ''), ...PROJ.extra].filter(Boolean))].sort((a, b) => a.localeCompare(b));
}
function inProj(r) { return !PROJ.cur || (r.project || '') === PROJ.cur; }
function setProject(p) {
  PROJ.cur = p; localStorage.setItem('project', p);
  rebuildRecSel();
  if (!$('lib').hidden && LIB.view !== 'storage') renderLib();
}
function newProject() {
  const v = (prompt('Name of the new project:') || '').trim().slice(0, 80);
  if (!v) return null;
  if (!PROJ.extra.includes(v)) { PROJ.extra.push(v); localStorage.setItem('projects', JSON.stringify(PROJ.extra)); }
  return v;
}
function projOptions(cur, first) {
  return `<option value="">${first}</option>` + projNames().map(p => `<option value="${esc(p)}"${p === cur ? ' selected' : ''}>${esc(p)}</option>`).join('') + '<option value="__new__">+ New project ...</option>';
}
// ---------- recordings ----------
function rebuildRecSel() {
  for (const r of S.recs) {                      // defaults, in case the program is older than this page
    r.expt = r.expt || 'Unsorted'; r.mouse = r.mouse || r.name; r.group = r.group || ''; r.session = r.session || ''; r.project = r.project || '';
  }
  const names = projNames();
  if (PROJ.cur && !names.includes(PROJ.cur)) { PROJ.cur = ''; localStorage.setItem('project', ''); }
  const ps = $('projSel');
  ps.hidden = !names.length;
  ps.innerHTML = '<option value="">All projects</option>' + names.map(p => `<option value="${esc(p)}">${esc(p)}</option>`).join('');
  ps.value = PROJ.cur;
  const sel = $('recSel');
  sel.innerHTML = '';
  const twice = {};                              // a mouse with more than one recording shows its session too
  for (const r of S.recs) twice[r.expt + '|' + r.mouse] = (twice[r.expt + '|' + r.mouse] || 0) + 1;
  let og = null, cur = null;
  for (const r of S.recs) {
    if (!inProj(r) && !(S.rec && S.rec.id === r.id)) continue;      // only the chosen project (and whatever is open)
    const key = r.expt + (r.group ? ' - ' + r.group : '');
    if (key !== cur) { og = document.createElement('optgroup'); og.label = cur = key; sel.appendChild(og); }
    const o = document.createElement('option');
    o.value = r.id; o.textContent = `${r.mouse}${twice[r.expt + '|' + r.mouse] > 1 && r.session ? ' - ' + r.session : ''} (${fmtTime(r.duration, 4000)})`;
    og.appendChild(o);
  }
  if (!$('lib').hidden && LIB.rows) loadLib();
  if (S.rec) sel.value = S.rec.id;
}
async function loadRecs(selectId) {
  S.recs = await api('/api/recordings');
  if (PROJ.cur && !S.recs.some(r => (r.project || '') === PROJ.cur)) { PROJ.cur = ''; localStorage.setItem('project', ''); }   // the chosen project holds nothing: show everything
  rebuildRecSel();
  $('recSel').hidden = !S.recs.length;
  $('empty').hidden = !!S.recs.length;
  let last = null; try { last = localStorage.getItem('lastRec'); } catch (e) { /* private mode */ }
  const want = S.recs.find(r => r.id === selectId) || S.recs.find(r => r.id === last) || S.recs[0];
  if (!selectId && !S.recs.some(r => r.id === last) && S.recs.length > 1) setTimeout(openLib, 0);   // nothing to return to: start in the Library
  openRec(want || null);
}
function openRec(rec) {
  S.gen++;
  S.rec = rec;
  S.ch = rec ? rec.channels.map(() => ({ data: null, busy: false, lo: -1, hi: 1 })) : [];
  S.marks = { a: 0, b: -1, count: 0, list: [], busy: false };
  S.undo = []; S.idMap.clear(); S.overview = null; S.stats = null; S.hrStrip = null; S.quality = null; clearSel();
  EV.data = null; EV.cur = -1; if (rec && !$('evPanel').hidden) setTimeout(loadEvents, 0);
  MY.list = []; closeQuick(); if (rec) loadMine();
  for (const b of [$('menuAuto'), $('menuZoom'), $('btnMeas'), $('btnTrend'), $('btnEvents'), $('btnAvg'), $('btnReport'), $('btnAddEv')]) b.disabled = !rec;
  AI.queue = null; if ($('queueBar')) $('queueBar').hidden = true;
  if (!$('avg').hidden) $('avg').hidden = true;
  if (!$('trend').hidden) $('trend').hidden = true;
  if (rec && !$('panel').hidden) setTimeout(renderPanel, 0);
  if (!rec) { invalidate(); return; }
  if (![...$('recSel').options].some(o => o.value === rec.id)) rebuildRecSel();      // opened from outside the chosen project
  $('recSel').value = rec.id;
  try { localStorage.setItem('lastRec', rec.id); } catch (e) { /* private mode */ }
  const ecg = rec.channels.findIndex(c => /ecg|ekg/i.test(c.name));
  S.active = ecg >= 0 ? ecg : 0;
  S.cursorT = Math.min(2.5, rec.duration / 2);
  setView(0, Math.min(5, rec.duration));
  loadOverview().catch(fail);
  loadHrStrip();
  loadQuality();
}
// ---- library: experiment > group > mouse > recordings, shown as a board ----
const LIB = { expt: null, rows: null, q: '', seq: 0, sel: new Set(),
  extra: (() => { try { return JSON.parse(localStorage.getItem('libExtra') || '{}'); } catch (e) { return {}; } })() };   // empty experiments / groups made here
const libSave = () => { try { localStorage.setItem('libExtra', JSON.stringify(LIB.extra)); } catch (e) { /* private mode */ } };
const libKey = r => `${r.name}|${r.start}|${Math.round(r.duration)}`;
async function openLib() {
  $('lib').hidden = false; pollJobs();
  if (!LIB.rows && S.recs.length) {       // the list is already known: show it at once, the details of each mouse follow
    LIB.rows = S.recs.map(r => ({ id: r.id, name: r.name, project: r.project, expt: r.expt, mouse: r.mouse, group: r.group, session: r.session, start: r.start,
      duration: r.duration, created: r.created, work: {}, pending: true, ecg: r.channels.some(c => c.fs >= 200) }));
    renderLib();
  } else if (!LIB.rows) $('libBody').innerHTML = '<p class="dim">Loading ...</p>';
  await loadLib();
}
async function loadLib() {
  const seq = ++LIB.seq;
  try {
    const rows = await api('/api/library');
    if (seq !== LIB.seq) return;
    LIB.rows = rows; renderLib();
  } catch (e) { fail(e); }
}
function libExpts() {
  const names = new Set((LIB.rows || []).filter(inProj).map(r => r.expt));
  for (const x of Object.keys(LIB.extra)) if (!(LIB.rows || []).some(r => r.expt === x)) names.add(x);      // new, still empty experiments
  return [...names].sort((a, b) => (a === 'Unsorted') - (b === 'Unsorted') || a.localeCompare(b));
}
function libBadges(r, dupOf) {
  const w = r.work || {}, b = [];
  if (r.pending) return '<span class="bd dimb">checking what has been done ...</span>';
  if (r.incomplete) b.push('<span class="bd warn" title="The import was cut short. Remove this copy and import the animal again.">import did not finish</span>');
  if (dupOf) b.push('<span class="bd warn" title="The same animal and time span is in the program more than once.">in twice</span>');
  if (w.by_hand) b.push(`<span class="bd good" title="Marks you placed by hand">${w.by_hand.toLocaleString()} by hand</span>`);
  const nb = Math.max(w.beats_ours || 0, w.beats_ponemah || 0);
  if (w.waves_ours && w.waves_ours >= 0.8 * nb) b.push('<span class="bd" title="Auto-mark has been run: P, QRS and T are marked">waves marked</span>');
  else if (w.waves_ours) b.push(`<span class="bd warn" title="Our wave marks cover only part of this recording. Use Analyse to mark all of it.">waves marked on ${w.waves_ours.toLocaleString()} of ${nb.toLocaleString()} beats</span>`);
  else if (w.beats_ours) b.push('<span class="bd" title="R peaks found, waves not marked yet">R peaks only</span>');
  else if (w.beats_ponemah) b.push('<span class="bd dimb" title="Only the marks that came with the Ponemah files. Use Auto-mark to add ours.">Ponemah marks only</span>');
  else b.push('<span class="bd dimb">no marks yet</span>');
  if (w.reviewed) b.push(`<span class="bd good" title="Arrhythmia events you confirmed or removed">${w.reviewed} reviewed</span>`);
  if (r.auto && r.auto.done) b.push(`<span class="bd good" title="Beats, waves, noisy stretches, intervals and arrhythmias were all worked out on ${new Date(r.auto.done * 1000).toLocaleString()}">analysed ${new Date(r.auto.done * 1000).toLocaleDateString()}</span>`);
  else if (r.ecg && !r.incomplete) b.push('<span class="bd dimb" title="Click Analyse to find beats, mark waves, flag noise, measure intervals and look for arrhythmias in one go">not analysed yet</span>');
  return b.join(' ');
}
// ---- storage: where everything is kept, how much room it takes, moving it ----
const STOR = { data: null, timer: 0, form: false };
const fmtBytes = n => n >= 1e9 ? (n / 1e9).toFixed(n >= 1e10 ? 0 : 1) + ' GB' : n >= 1e6 ? (n / 1e6).toFixed(0) + ' MB' : n >= 1e3 ? (n / 1e3).toFixed(0) + ' KB' : n + ' bytes';
async function loadStorage() {
  clearTimeout(STOR.timer);
  try { STOR.data = await api('/api/storage'); } catch (e) { fail(e); return; }
  if (LIB.view !== 'storage' || $('lib').hidden) return;
  renderStorage();
  if (STOR.data.move.state === 'running') STOR.timer = setTimeout(loadStorage, 1500);
}
function renderStorage() {
  const d = STOR.data, body = $('libBody');
  if (!d) { body.innerHTML = '<p class="dim">Adding up what is stored ...</p>'; return; }
  const sum = k => d.recordings.reduce((a, r) => a + (r[k] || 0), 0), mv = d.move;
  const total = sum('signal') + sum('marks_bytes') + sum('results');
  let h = `<div class="stor"><div class="row" style="align-items:center"><button id="stBack">&larr; Back to the mice</button></div>
    <h3>Where everything is kept</h3>
    <div class="stpath"><code>${esc(d.folder)}</code><button id="stOpen">Open folder</button><button id="stChange">Change location ...</button></div>
    <p class="dim">The program keeps its own copy of every recording in this folder, one folder per recording holding the signal, the marks, your arrhythmia verdicts and the stored results. The files you imported from are only read once and are never needed again or changed, so they can be moved or archived.
      ${d.disk ? ` Free space on this drive: ${fmtBytes(d.disk.free)}.` : ''}</p>`;
  if (d.synced) h += '<div class="libwarn">This folder is inside a cloud-synced folder (OneDrive or similar). Every change is uploaded again, which slows the program and can lock files while you work. A folder outside it is better: use "Change location".</div>';
  if (mv.state === 'running') h += `<div class="status busy"><i></i><span>Moving to ${esc(mv.to)}: ${esc(mv.label)} (${Math.round((mv.frac || 0) * 100)}%). Keep the program open.</span></div>`;
  else if (mv.state === 'error') h += `<div class="status err"><i></i><span>The move stopped and nothing was switched: ${esc(mv.label)}</span></div>`;
  else if (mv.state === 'done') h += `<div class="status ok"><i></i><span>Now using ${esc(mv.to)}.${d.previous && d.previous.there ? ` The earlier folder (${esc(d.previous.folder)}) was left as it was; once you are happy, delete it in Explorer to free the space.` : ''}</span></div>`;
  if (STOR.form && mv.state !== 'running') h += `<div class="stform"><b>New location</b>
      <div class="row"><input type="text" id="stPath" spellcheck="false" placeholder="Full path, for example D:\\Telemetry data" value="${esc(STOR.path || d.default)}"></div>
      <label><input type="radio" name="stMode" value="move" checked> Move my recordings there <span class="dim">(each one is copied and checked, then the program switches; the present folder is left untouched)</span></label>
      <label><input type="radio" name="stMode" value="use"> Just use that folder <span class="dim">(empty, or one that already holds recordings, for example on a shared drive)</span></label>
      <div class="row"><button id="stGo" class="accent" ${d.busy ? 'disabled title="An analysis is running"' : ''}>Go</button><button id="stCancel">Cancel</button><span class="dim">${fmtBytes(total)} to copy. The choice is remembered in ${esc(d.settings_file)}.</span></div></div>`;
  h += `<h3>What is stored <span class="dim">${d.recordings.length} recordings, ${fmtBytes(total)}</span></h3>
    <table class="sttab"><tr><th>Mouse</th><th>Recorded</th><th>Signal copy</th><th>Marks</th><th>Verdicts</th><th>Results</th><th>Analysed</th><th>Imported from</th><th></th></tr>`;
  for (const r of d.recordings) {
    const s = r.source, from = s.format === 'ponemah' ? `Ponemah, ${s.files} file${s.files === 1 ? '' : 's'}<small title="${esc(s.folder)}">${esc(s.folder)}</small><small class="${s.there ? '' : 'gone'}">${s.there ? 'originals still there' : 'originals no longer there (not needed)'}</small>`
      : s.format === 'file' ? `File ${esc(s.file || '')}` : (r.duration === 1800 && !r.start ? 'Made by the program (demo)' : 'Not recorded');
    h += `<tr><td><b>${esc(r.mouse)}</b><small>${esc(r.expt)}${r.group ? ' &middot; ' + esc(r.group) : ''}</small></td>
      <td>${esc((r.start || '').slice(0, 16) || '-')}<small>${fmtTime(r.duration, 4000)}</small></td><td>${fmtBytes(r.signal)}</td>
      <td>${r.marks === null ? '<span class="gone">not converted yet</span>' : r.marks.toLocaleString() + `<small>${fmtBytes(r.marks_bytes)}</small>`}</td>
      <td>${r.verdicts === null ? '-' : r.verdicts}</td><td>${fmtBytes(r.results)}</td><td>${r.analysed ? new Date(r.analysed * 1000).toLocaleDateString() : '<span class="dim">no</span>'}</td>
      <td class="from">${from}</td><td><button data-stopen="${r.id}" title="Show this recording's folder in Explorer">Folder</button></td></tr>`;
  }
  h += `<tr class="tot"><td>Total</td><td></td><td>${fmtBytes(sum('signal'))}</td><td>${sum('marks').toLocaleString()}<small>${fmtBytes(sum('marks_bytes'))}</small></td><td>${sum('verdicts')}</td><td>${fmtBytes(sum('results'))}</td><td></td><td></td><td></td></tr></table>
    <p class="dim">To back up or hand over one mouse, copy its folder; a recording folder copied into the data folder of another computer appears in that program's Library.</p>`;
  if (d.leftovers.n || d.old_db) {
    h += '<h3>Tidy up</h3>';
    if (d.leftovers.n) h += `<div class="stline"><span>${d.leftovers.n} leftover folder${d.leftovers.n === 1 ? '' : 's'} from interrupted imports and tests, ${fmtBytes(d.leftovers.bytes)}. They hold no recording that shows in the Library.</span><button id="stLeft">Remove them</button></div>`;
    if (d.old_db) h += d.old_db.waiting.length
      ? `<div class="stline"><span>Marks database of the earlier version, ${fmtBytes(d.old_db.bytes)}. Still needed: ${d.old_db.waiting.length} recording${d.old_db.waiting.length === 1 ? ' has' : 's have'} not been converted yet (it happens when each is first opened).</span></div>`
      : `<div class="stline"><span>Marks database of the earlier version, ${fmtBytes(d.old_db.bytes)}. Every mark and verdict in it has been copied into the recording folders above, so it is no longer read. Keep it for a while as a safety copy if you like.</span><button id="stOld" class="danger">Delete it</button></div>`;
  }
  body.innerHTML = h + '</div>';
  $('stBack').onclick = () => { LIB.view = 'board'; renderLib(); };
  $('stOpen').onclick = () => api('/api/storage/open', { json: {} }).catch(fail);
  $('stChange').onclick = () => { STOR.form = !STOR.form; renderStorage(); if ($('stPath')) $('stPath').focus(); };
  for (const b of body.querySelectorAll('button[data-stopen]')) b.onclick = () => api('/api/storage/open', { json: { rec: b.dataset.stopen } }).catch(fail);
  if ($('stCancel')) $('stCancel').onclick = () => { STOR.form = false; renderStorage(); };
  if ($('stGo')) $('stGo').onclick = async () => {
    const path = $('stPath').value.trim(), mode = body.querySelector('input[name=stMode]:checked').value;
    STOR.path = path;
    if (!path || !confirm(mode === 'move'
      ? `Copy all recordings (${fmtBytes(total)}) to\n${path}\nand use that folder from now on?\n\nThe present folder is left exactly as it is. Keep the program open until the copy has finished.`
      : `Use\n${path}\nas the data folder from now on?\n\nNothing is copied. The recordings in the present folder stay where they are and will no longer show in the Library until you switch back.`)) return;
    try { await api('/api/storage/location', { json: { path, mode } }); STOR.form = false; await loadStorage(); if (mode === 'use') await storageSwitched(); else watchMove(); } catch (e) { fail(e); } };
  if ($('stLeft')) $('stLeft').onclick = async () => {
    if (!confirm(`Remove ${d.leftovers.n} leftover folders (${fmtBytes(d.leftovers.bytes)})?\n\nThese are unfinished imports and test data with no recording in the Library. Folders changed in the last hour are kept, in case an import is running.`)) return;
    try { const r = await api('/api/storage/clean', { json: { what: 'leftovers' } }); toast(`Freed ${fmtBytes(r.freed)}`); loadStorage(); } catch (e) { fail(e); } };
  if ($('stOld')) $('stOld').onclick = async () => {
    if (!confirm(`Delete the earlier version's marks database (${fmtBytes(d.old_db.bytes)})?\n\nIts contents were copied into the recording folders and checked. This cannot be undone.`)) return;
    try { const r = await api('/api/storage/clean', { json: { what: 'old_db' } }); toast(`Freed ${fmtBytes(r.freed)}`); loadStorage(); } catch (e) { fail(e); } };
}
function watchMove() {            // the move runs in the background: when it finishes, reload everything from the new place
  const tick = async () => {
    await loadStorage();
    const st = STOR.data && STOR.data.move.state;
    if (st === 'running') setTimeout(tick, 1500); else if (st === 'done') storageSwitched();
  };
  setTimeout(tick, 1500);
}
async function storageSwitched() {
  LIB.rows = null;
  await loadRecs(S.rec && S.rec.id).catch(fail);
  toast('The data folder has changed. Everything shown now comes from the new place.');
  if (!$('lib').hidden && LIB.view === 'storage') loadStorage();
}
function renderLib() {
  if (LIB.view === 'storage') { renderStorage(); return; }
  const body = $('libBody'), rows = LIB.rows || [];
  const expts = libExpts();
  if (!expts.length) { body.innerHTML = '<p class="dim">Nothing here yet. Use "Add Ponemah folder" or "Add file" above.</p>'; return; }
  if (!expts.includes(LIB.expt)) LIB.expt = (S.rec && expts.includes(S.rec.expt)) ? S.rec.expt : expts[0];
  const X = LIB.expt, mine = rows.filter(r => r.expt === X);
  // copies of the same recording: the one holding the most work is the one to keep
  const byKey = {};
  for (const r of rows) (byKey[libKey(r)] = byKey[libKey(r)] || []).push(r);
  const score = r => (r.work.by_hand || 0) * 1e6 + (r.work.reviewed || 0) * 1e6 + (r.work.waves_ours ? 1e5 : 0) + (r.incomplete ? -1e4 : 0) - r.created / 1e12;
  const extraCopies = [];
  for (const g of Object.values(byKey)) if (g.length > 1) { const keep = g.slice().sort((a, b) => score(b) - score(a))[0]; for (const r of g) if (r !== keep) extraCopies.push(r); }
  const safe = extraCopies.filter(r => !r.work.by_hand && !r.work.reviewed);
  let h = '';
  if (extraCopies.length) h += `<div class="libwarn"><b>${extraCopies.length} recording${extraCopies.length > 1 ? 's are' : ' is'} in the program twice.</b> The copy holding your marks and review is kept as the main one.${safe.length ? ` <button id="libDedupe">Remove the ${safe.length} extra cop${safe.length > 1 ? 'ies' : 'y'} that hold none of your work</button>` : ''}</div>`;
  const xProj = (mine[0] && mine[0].project) || '';
  h += `<div class="libgrid"><nav class="libnav"><div class="navh">Project</div><select id="libProj" title="Show only the experiments of one project, here and in the list of recordings at the top">${projOptions(PROJ.cur, 'All projects')}</select><div class="navh">Experiments</div>`;
  for (const x of expts) {
    const n = new Set(rows.filter(r => r.expt === x).map(r => r.mouse)).size;
    h += `<button class="xbtn ${x === X ? 'on' : ''}" data-x="${esc(x)}" title="Click to show. Drop a mouse here to move it into this experiment.">${esc(x)}<small>${n} ${n === 1 ? 'mouse' : 'mice'}</small></button>`;
  }
  h += '<button id="libNewX" class="ghost">+ New experiment</button></nav><section class="libmain">';
  const groups = [...new Set(['', ...mine.map(r => r.group), ...(LIB.extra[X] || [])])].sort((a, b) => (b === '') - (a === '') || a.localeCompare(b));
  const nm = new Set(mine.map(r => r.mouse)).size;
  h += `<div class="libhead"><h3>${esc(X)}</h3><button id="libRenX" title="Rename this experiment">Rename</button><label class="xproj" title="The project this experiment belongs to">in project <select id="libXProj">${projOptions(xProj, 'none')}</select></label><span class="dim">${nm} ${nm === 1 ? 'mouse' : 'mice'}, ${mine.length} recording${mine.length === 1 ? '' : 's'}</span>
    <span style="flex:1"></span><input type="search" id="libQ" placeholder="Find a mouse ..." value="${esc(LIB.q)}"><button id="libNewG">+ New group</button></div>
    <p class="dim tip">To sort mice into groups: tick them and choose where they go, or drag a mouse onto a group, or use the menu on its card. Click a name to rename it.</p>`;
  for (const m of [...LIB.sel]) if (!mine.some(r => r.mouse === m)) LIB.sel.delete(m);
  if (LIB.sel.size) h += `<div class="selbar"><b>${LIB.sel.size} ${LIB.sel.size === 1 ? 'mouse' : 'mice'} ticked</b>
    <label>Put in group <select id="selG"><option value="\u0001">choose ...</option>${groups.map(o => `<option value="${esc(o)}">${o ? esc(o) : 'No group'}</option>`).join('')}<option value="\u0000new">New group ...</option></select></label>
    <label>Move to experiment <select id="selX"><option value="\u0001">choose ...</option>${expts.filter(x => x !== X).map(x => `<option value="${esc(x)}">${esc(x)}</option>`).join('')}<option value="\u0000new">New experiment ...</option></select></label>
    <button id="selAna" title="Analyse every ticked mouse, one after the other, in the background">Analyse</button><button id="selNone">Untick all</button></div>`;
  h += '<div class="cols">';
  const q = LIB.q.trim().toLowerCase();
  for (const g of groups) {
    const inG = mine.filter(r => r.group === g), mice = [...new Set(inG.map(r => r.mouse))].sort();
    if (g === '' && !mice.length && groups.length > 1) continue;
    h += `<div class="col" data-g="${esc(g)}"><div class="colh"><b ${g ? `data-reng="${esc(g)}" title="Click to rename this group"` : ''}>${g ? esc(g) : 'No group yet'}</b><span class="dim">${mice.length}${mice.length > 1 ? ` &middot; <a data-all="${esc(g)}" title="Tick or untick every mouse in this group">tick all</a>` : ''}</span></div>`;
    for (const m of mice) {
      if (q && !m.toLowerCase().includes(q)) continue;
      const recs = inG.filter(r => r.mouse === m).sort((a, b) => (a.start || '').localeCompare(b.start || '') || a.created - b.created);
      h += `<div class="mcard ${LIB.sel.has(m) ? 'picked' : ''}" draggable="true" data-m="${esc(m)}"><div class="mname"><input type="checkbox" data-pick="${esc(m)}" ${LIB.sel.has(m) ? 'checked' : ''} title="Tick to move or analyse several mice at once"><b data-renm="${esc(m)}" title="Click to rename this mouse">${esc(m)}</b>
        <select data-moveg="${esc(m)}" title="Put this mouse in a group">${groups.map(o => `<option value="${esc(o)}" ${o === g ? 'selected' : ''}>${o ? esc(o) : 'No group'}</option>`).join('')}<option value="\u0000new">New group ...</option></select></div>`;
      for (const r of recs) {
        const dup = byKey[libKey(r)].length > 1;
        h += `<div class="rrow ${S.rec && S.rec.id === r.id ? 'cur' : ''}" data-id="${r.id}"><div class="rtop"><span class="sess" data-rens="${r.id}" title="Click to name this recording (for example baseline, day 7)">${esc(r.session || 'recording')}</span>
          <span class="dim">${esc((r.start || '').slice(r.session === (r.start || '').slice(0, 10) ? 11 : 0, 16))} &middot; ${fmtTime(r.duration, 4000)}</span><span style="flex:1"></span>
          ${r.ecg && !r.incomplete ? `<button data-ana="${r.id}" title="Find beats, mark waves, flag noisy stretches, measure intervals and look for arrhythmias, in one go, in the background">${r.auto ? 'Analyse again' : 'Analyse'}</button><button data-rep="${r.id}" title="One-page summary to print or save as PDF">Report</button>` : ''}
          <button data-open="${r.id}" class="accent">Open</button><button data-del="${r.id}" class="x" title="Remove this recording from the program (original files are not touched)">&times;</button></div>
          <div class="bds">${libBadges(r, dup)}</div><div class="jobline" data-job="${r.id}"></div></div>`;
      }
      h += '</div>';
    }
    if (!mice.length) h += '<div class="dim empty">Drop a mouse here</div>';
    h += '</div>';
  }
  h += '</div></section></div>';
  body.innerHTML = h;
  const info = (id, json) => api(`/api/rec/${id}/info`, { json });
  const after = async () => { await refreshRecs(); await loadLib(); };
  const recsOf = m => mine.filter(r => r.mouse === m);
  const setGroup = async (m, g) => { try { await info(recsOf(m)[0].id, { group: g }); await after(); } catch (e) { fail(e); } };
  const setGroups = async (ms, g) => { try { for (const m of ms) if (recsOf(m).length && recsOf(m)[0].group !== g) await info(recsOf(m)[0].id, { group: g }); LIB.sel.clear(); await after(); toast(`${ms.length} ${ms.length === 1 ? 'mouse' : 'mice'} put in ${g ? '"' + g + '"' : 'no group'}`); } catch (e) { fail(e); await after(); } };
  for (const cb of body.querySelectorAll('input[data-pick]')) cb.onchange = () => { cb.checked ? LIB.sel.add(cb.dataset.pick) : LIB.sel.delete(cb.dataset.pick); renderLib(); };
  for (const a of body.querySelectorAll('a[data-all]')) a.onclick = () => { const ms = [...new Set(mine.filter(r => r.group === a.dataset.all).map(r => r.mouse))], all = ms.every(m => LIB.sel.has(m)); for (const m of ms) all ? LIB.sel.delete(m) : LIB.sel.add(m); renderLib(); };
  if ($('selNone')) {
    $('selNone').onclick = () => { LIB.sel.clear(); renderLib(); };
    $('selG').onchange = () => { let g = $('selG').value; if (g === '\u0001') return; if (g === '\u0000new') { g = newGroup(); if (!g) { renderLib(); return; } } setGroups([...LIB.sel], g); };
    $('selX').onchange = async () => {
      let x = $('selX').value; if (x === '\u0001') return;
      if (x === '\u0000new') { x = (prompt('Name of the new experiment:') || '').trim().slice(0, 80); if (!x) { renderLib(); return; } }
      try { for (const m of LIB.sel) for (const r of recsOf(m)) await info(r.id, { expt: x }); toast(`${LIB.sel.size} moved to "${x}"`); LIB.sel.clear(); await after(); } catch (e) { fail(e); await after(); } };
    $('selAna').onclick = async () => {
      const todo = [...LIB.sel].flatMap(recsOf).filter(r => r.ecg && !r.incomplete);
      if (!todo.length || !confirm(`Analyse ${todo.length} recording${todo.length === 1 ? '' : 's'} now, one after the other?\n\n${todo.map(r => r.mouse).join('\n')}\n\nFor each: beats are found and P, QRS and T marked on the whole recording with the current rules, noisy stretches flagged, intervals measured, arrhythmias looked for. Our earlier automatic marks are replaced; marks placed by hand and your arrhythmia verdicts are kept.\n\nAbout 3 to 5 minutes per 24-hour recording, in the background.`)) return;
      try { for (const r of todo) await api(`/api/rec/${r.id}/analyse`, { json: {} }); LIB.sel.clear(); renderLib(); pollJobs(); } catch (e) { fail(e); } };
  }
  const newGroup = () => { const g = (prompt('Name of the new group (for example WT, KO, treated):') || '').trim().slice(0, 80); if (g) { LIB.extra[X] = [...new Set([...(LIB.extra[X] || []), g])]; libSave(); } return g; };
  for (const b of body.querySelectorAll('.xbtn')) {
    b.onclick = () => { LIB.expt = b.dataset.x; renderLib(); };
    b.ondragover = e => { e.preventDefault(); b.classList.add('drop'); }; b.ondragleave = () => b.classList.remove('drop');
    b.ondrop = async e => { e.preventDefault(); const m = e.dataTransfer.getData('text/plain'); if (!m || b.dataset.x === X) return;
      try { for (const r of recsOf(m)) await info(r.id, { expt: b.dataset.x }); await after(); } catch (err) { fail(err); } };
  }
  for (const c of body.querySelectorAll('.col')) {
    c.ondragover = e => { e.preventDefault(); c.classList.add('drop'); }; c.ondragleave = () => c.classList.remove('drop');
    c.ondrop = e => { e.preventDefault(); c.classList.remove('drop'); const m = e.dataTransfer.getData('text/plain'); if (!m || !recsOf(m).length) return;
      if (LIB.sel.has(m)) setGroups([...LIB.sel], c.dataset.g);          // dragging a ticked mouse takes all the ticked ones along
      else if (recsOf(m)[0].group !== c.dataset.g) setGroup(m, c.dataset.g); };
  }
  for (const c of body.querySelectorAll('.mcard')) c.ondragstart = e => { e.dataTransfer.setData('text/plain', c.dataset.m); e.dataTransfer.effectAllowed = 'move'; };
  for (const s of body.querySelectorAll('select[data-moveg]')) s.onchange = () => { let g = s.value; if (g === '\u0000new') { g = newGroup(); if (!g) { renderLib(); return; } } setGroup(s.dataset.moveg, g); };
  for (const el of body.querySelectorAll('[data-renm]')) el.onclick = async () => {
    const v = (prompt('Name of this mouse:', el.dataset.renm) || '').trim(); if (!v || v === el.dataset.renm) return;
    try { for (const r of recsOf(el.dataset.renm)) await info(r.id, { mouse: v }); await after(); } catch (e) { fail(e); } };
  for (const el of body.querySelectorAll('[data-rens]')) el.onclick = async () => {
    const r = rows.find(q => q.id === el.dataset.rens), v = prompt('Name of this recording (for example baseline, day 7, after isoproterenol):', r.session);
    if (v === null || v.trim() === r.session) return;
    try { await info(r.id, { session: v.trim() }); await after(); } catch (e) { fail(e); } };
  for (const el of body.querySelectorAll('[data-reng]')) el.onclick = async () => {
    const old = el.dataset.reng, v = (prompt('Name of this group:', old) || '').trim(); if (!v || v === old) return;
    LIB.extra[X] = (LIB.extra[X] || []).map(g => g === old ? v : g); libSave();
    try { for (const m of new Set(mine.filter(r => r.group === old).map(r => r.mouse))) await info(recsOf(m)[0].id, { group: v }); await after(); } catch (e) { fail(e); } };
  renderJobs();
  for (const b of body.querySelectorAll('button[data-rep]')) b.onclick = () => openReport(b.dataset.rep);
  for (const b of body.querySelectorAll('button[data-ana]')) b.onclick = async () => {
    const r = rows.find(q => q.id === b.dataset.ana), w = r.work || {};
    if (!confirm(`Analyse "${r.mouse}${r.session ? ' - ' + r.session : ''}" now?\n\nThis finds the beats and marks P, QRS and T on the whole recording with the current rules, flags noisy stretches, measures the intervals and looks for arrhythmias.\n\n${w.waves_ours || w.beats_ours ? 'Our earlier automatic marks on this recording are replaced. ' : ''}Marks you placed by hand${w.reviewed ? ' and your arrhythmia verdicts' : ''} are kept.\n\nA 24-hour recording takes several minutes. It runs in the background: you can keep working.`)) return;
    try { await api(`/api/rec/${r.id}/analyse`, { json: {} }); pollJobs(); } catch (e) { fail(e); } };
  for (const b of body.querySelectorAll('button[data-open]')) b.onclick = () => { $('lib').hidden = true; openRec(S.recs.find(r => r.id === b.dataset.open)); };
  for (const b of body.querySelectorAll('button[data-del]')) b.onclick = async () => {
    const r = rows.find(q => q.id === b.dataset.del), w = r.work || {};
    const holds = [w.by_hand ? `${w.by_hand} marks you placed by hand` : '', w.reviewed ? `${w.reviewed} arrhythmia verdicts` : '', w.waves_ours ? 'our wave marks' : ''].filter(Boolean).join(', ');
    if (!confirm(`Remove "${r.mouse}${r.session ? ' - ' + r.session : ''}" from the program?\n\n${holds ? 'This copy holds: ' + holds + '. ' : ''}Its copy of the signal, its marks, measurements and review are deleted and cannot be brought back. The original files on disk are not touched.`)) return;
    try { await api(`/api/rec/${r.id}`, { method: 'DELETE' }); await refreshRecs(S.rec && S.rec.id === r.id); await loadLib(); } catch (e) { fail(e); } };
  $('libRenX').onclick = async () => {
    const v = (prompt('New name for this experiment:', X) || '').trim(); if (!v || v === X) return;
    if (LIB.extra[X]) { LIB.extra[v] = LIB.extra[X]; delete LIB.extra[X]; libSave(); }
    LIB.expt = v;
    try { for (const r of mine) await info(r.id, { expt: v }); await after(); } catch (e) { fail(e); } };
  $('libNewX').onclick = () => { const v = (prompt('Name of the new experiment:') || '').trim().slice(0, 80); if (!v) return; LIB.extra[v] = LIB.extra[v] || []; libSave(); LIB.expt = v; renderLib(); };
  $('libNewG').onclick = () => { if (newGroup()) renderLib(); };
  $('libProj').onchange = e => { let v = e.target.value; if (v === '__new__') { v = newProject(); if (v === null) { renderLib(); return; } } LIB.expt = null; setProject(v); if (v && !libExpts().length) toast(`"${v}" is empty so far: choose All projects, open an experiment and put it "in project" ${v}`); };
  $('libXProj').onchange = async e => {
    let v = e.target.value; if (v === '__new__') { v = newProject(); if (v === null) { renderLib(); return; } }
    if (!mine.length) { toast('Add a recording to this experiment first'); renderLib(); return; }
    try { await info(mine[0].id, { project: v }); if (PROJ.cur && v !== PROJ.cur) { PROJ.cur = v; localStorage.setItem('project', v); } toast(v ? `"${X}" is now in project "${v}"` : `"${X}" is in no project now`); await after(); } catch (err) { fail(err); } };
  $('libQ').oninput = e => { LIB.q = e.target.value; const pos = e.target.selectionStart; renderLib(); const n = $('libQ'); n.focus(); n.setSelectionRange(pos, pos); };
  if ($('libDedupe')) $('libDedupe').onclick = async () => {
    if (!confirm(`Remove ${safe.length} extra cop${safe.length > 1 ? 'ies' : 'y'}?\n\n${safe.map(r => `${r.mouse} (added ${new Date(r.created * 1000).toLocaleString()})`).join('\n')}\n\nThese hold no marks placed by hand and no arrhythmia review. The other copy of each animal stays. This cannot be undone; the original files on disk are not touched.`)) return;
    try { for (const r of safe) await api(`/api/rec/${r.id}`, { method: 'DELETE' }); await refreshRecs(S.rec && safe.some(r => r.id === S.rec.id)); await loadLib(); } catch (e) { fail(e); } };
}
// reload the list without disturbing the recording that is open (unless it was removed)
async function refreshRecs(reopen) {
  if (reopen) return loadRecs();
  const keep = S.rec && S.rec.id, open = S.rec;
  S.recs = await api('/api/recordings');
  const now = S.recs.find(r => r.id === keep);
  if (!now) return loadRecs();
  Object.assign(open, { expt: now.expt, mouse: now.mouse, group: now.group, session: now.session, name: now.name });
  S.recs[S.recs.indexOf(now)] = open;
  rebuildRecSel();
}
async function importFile(file) {
  toast(`Importing ${file.name} ...`);
  try {
    const meta = await api(`/api/import?name=${encodeURIComponent(file.name)}`, { body: file });
    toast(meta.already ? 'That file was added before: opening the existing recording' : `Imported ${meta.channels.length} channel(s). Analysing it in the background ...`);
    await loadRecs(meta.id); pollJobs();
  } catch (e) { fail(e); }
}
async function pnmScan() {
  const path = $('pnmPath').value.trim(), list = $('pnmList');
  if (!path) return;
  try { localStorage.setItem('pnmPath', path); } catch (e) { /* private mode */ }
  list.textContent = 'Scanning ...';
  try {
    const r = await api('/api/ponemah/scan', { json: { path } });
    list.innerHTML = '';
    if (!r.subjects.length) { list.textContent = 'No .PnmWav files found in that folder.'; return; }
    for (const s of r.subjects) {
      const row = document.createElement('div'); row.className = 'subj';
      const name = document.createElement('b'); name.textContent = s.subject;
      const info = document.createElement('span'); info.className = 'dim';
      info.textContent = `${s.hours} h from ${s.start}${s.has_marks ? '' : ' (no marks file)'}`;
      const btn = document.createElement('button');
      let have = s.imported || (S.recs.find(q => q.name === s.subject && q.source && q.source.folder === r.folder) || {}).id;
      const setHave = id => { have = id; btn.disabled = false; btn.textContent = 'Already added: open'; btn.classList.remove('todo'); info.textContent = info.textContent.replace(/ - already in the program$/, '') + ' - already in the program'; };
      btn.textContent = 'Import'; btn.classList.add('todo');
      btn.onclick = async () => {
        if (have) { $('pnm').hidden = true; const t = S.recs.find(q => q.id === have); if (t) openRec(t); else await loadRecs(have); return; }
        btn.disabled = true; btn.textContent = 'Importing ...';
        try {
          const meta = await api('/api/ponemah/import', { json: { path: r.folder, subject: s.subject, marks: $('pnmMarks').checked, expt: $('pnmExpt').value.trim(), analyse: $('pnmAuto').checked } });
          pollJobs();
          toast(meta.already ? `${s.subject} was already added: nothing was copied again` : `Imported ${s.subject}: ${(meta.duration / 3600).toFixed(1)} h, ${meta.source.marks.toLocaleString()} Ponemah marks`);
          setHave(meta.id);
          await refreshRecs(!S.rec);
          if (!$('lib').hidden) loadLib();
        } catch (e) { btn.disabled = false; btn.textContent = 'Import'; fail(e); }
      };
      row.append(name, info, btn); list.appendChild(row);
      if (have) setHave(have);
    }
    const todo = () => [...list.querySelectorAll('button.todo')].filter(b => !b.disabled);
    $('pnmAll').hidden = todo().length < 2;
    $('pnmAll').onclick = async () => { $('pnmAll').disabled = true; for (const b of todo()) await b.onclick(); $('pnmAll').disabled = false; $('pnmAll').hidden = true; };
  } catch (e) { list.textContent = e.message; }
}
async function makeDemo() {
  toast('Generating 30 min of synthetic mouse ECG ...');
  try { const meta = await api('/api/demo?minutes=30', { json: {} }); await loadRecs(meta.id); toast('Demo recording ready'); }
  catch (e) { fail(e); }
}

// ---------- marks ----------
function insertMark(m) {
  const L = S.marks.list;
  if (!L) return;
  let i = L.length;
  while (i > 0 && L[i - 1].t > m.t) i--;
  L.splice(i, 0, m);
}
function removeLocal(id) {
  const L = S.marks.list;
  if (!L) return;
  const i = L.findIndex(m => m.id === id);
  if (i >= 0) L.splice(i, 1);
}
const realId = id => { while (S.idMap.has(id)) id = S.idMap.get(id); return id; };
async function apiAdd(t, label, source, snap) {
  const m = await api(`/api/rec/${S.rec.id}/marks`, { json: { t, label, source, snap, ch: S.active } });
  insertMark(m);
  return m;
}
async function apiDel(id) {
  id = realId(id);
  const m = await api(`/api/rec/${S.rec.id}/marks/${encodeURIComponent(id)}`, { method: 'DELETE' });
  removeLocal(id);
  return m;
}
// Mark edits run one at a time, in the order the keys were pressed, so a fast
// "place, undo" can never undo the wrong thing.
let chain = Promise.resolve();
const queue = fn => { chain = chain.then(fn).catch(fail); return chain; };
const place = label => { const t = S.cursorT; return queue(() => placeAt(label, t)); };
async function placeAt(label, t) {
  if (!S.rec) return;
  if (!S.marks.list) { toast('Zoom in to place marks'); return; }
  try {
    const m = await apiAdd(t, label, 'manual', $('snap').checked);
    const ops = [{ op: 'add', mark: m }];
    // a new mark replaces a same-type mark sitting almost on top of it
    for (const o of S.marks.list.filter(o => o.id !== m.id && o.label === label && Math.abs(o.t - m.t) <= REPLACE_WIN)) {
      await apiDel(o.id);
      ops.push({ op: 'del', mark: o });
    }
    S.undo.push(ops);
    S.session++;
    $('hudSession').textContent = `placed this session: ${S.session}`;
    S.pops.push({ t: m.t, color: COLOR[label], start: performance.now() });
    refreshStats(); invalidate();
  } catch (e) { fail(e); }
}
function nearestMark(maxPx) {
  const L = S.marks.list;
  if (!L) return null;
  let best = null, bd = maxPx / S.W * span();
  for (const m of L) { const d = Math.abs(m.t - S.cursorT); if (d <= bd) { bd = d; best = m; } }
  return best;
}
function deleteNearest() {
  const m = nearestMark(12);
  if (!m) { toast('No mark under the cursor'); return; }
  return queue(() => deleteMark(m));
}
async function deleteMark(m) {
  try { await apiDel(m.id); S.undo.push([{ op: 'del', mark: m }]); refreshStats(); invalidate(); }
  catch (e) { fail(e); }
}
// remove every mark on the beat under the cursor (from the sets of marks being shown)
const deleteBeat = () => { const t = S.cursorT; return queue(() => removeBulk({ beat: t }, 'No beat under the cursor')); };
async function removeBulk(body, none) {
  if (!S.rec) return;
  body.sources = shownSrc();
  try {
    const r = await api(`/api/rec/${S.rec.id}/marks/remove`, { json: body });
    if (!r.removed) { toast(none); return; }
    if (r.marks) { S.undo.push([{ op: 'bulk', marks: r.marks }]); for (const m of r.marks) removeLocal(m.id); }
    toast(`Removed ${r.removed.toLocaleString()} mark${r.removed === 1 ? '' : 's'}` + (r.marks ? ' (Ctrl+Z puts them back)' : ' (too many to undo)'));
    if (body.beat !== undefined && r.r !== null) S.pops.push({ t: r.r, color: TH.dim, start: performance.now() });
    loadMarks(true); refreshStats(); invalidate();
  } catch (e) { fail(e); }
}
// ---------- selected area ----------
function clearSel() { S.caliper = null; const b = $('selBar'); if (b) b.hidden = true; invalidate(); }
function selRange() { const c = S.caliper; return c ? [Math.min(c.a, c.b), Math.max(c.a, c.b)] : null; }
function showSelBar(confirming) {
  const bar = $('selBar'), r = selRange();
  if (!r || r[1] - r[0] <= 0) { bar.hidden = true; return; }
  const d = r[1] - r[0];
  const len = d < 1 ? (d * 1000).toFixed(1) + ' ms' : d < 120 ? d.toFixed(2) + ' s' : fmtTime(d, 4000);
  bar.hidden = false;
  if (confirming) {
    bar.innerHTML = `<span>${esc(confirming)}</span><button class="danger" id="selYes">Yes, remove them</button><button id="selNo">No</button>`;
    $('selYes').onclick = () => { const [t0, t1] = r; clearSel(); queue(() => removeBulk({ t0, t1 }, 'No marks there')); };
    $('selNo').onclick = () => showSelBar();
    return;
  }
  bar.innerHTML = `<span>Selected <b>${len}</b> (${fmtTime(r[0], d)} to ${fmtTime(r[1], d)})</span><button id="selEv" class="accent" title="Enter a rhythm event over this area (D)">Rhythm event here</button><button class="danger" id="selDel">Remove marks here</button><button id="selZoom">Zoom to it</button><span class="dim selhint">Shift+click moves an end (scroll first if you need to)</span><button id="selClear">Cancel</button>`;
  $('selClear').onclick = clearSel;
  $('selEv').onclick = openQuick;
  $('selZoom').onclick = () => { clearSel(); setView(r[0], r[1]); };
  $('selDel').onclick = async () => {
    try {
      const c = await api(`/api/rec/${S.rec.id}/marks/count?t0=${r[0]}&t1=${r[1]}&${srcParam()}`);
      const names = { manual: 'placed by hand', auto: 'ours', ponemah: "Ponemah's" };
      const parts = Object.keys(names).filter(k => c[k]).map(k => `${c[k].toLocaleString()} ${names[k]}`);
      const total = Object.values(c).reduce((a, b) => a + b, 0);
      if (!total) { toast('There are no marks in the selected area'); return; }
      showSelBar(`Remove ${total.toLocaleString()} mark${total === 1 ? '' : 's'} from this area (${parts.join(', ')})?`);
    } catch (e) { fail(e); }
  };
}
function setSelMode(on) {
  if (on && S.measMode) setMeasMode(false);
  S.selMode = on; plot.style.cursor = on ? 'col-resize' : 'crosshair';
  const b = $('btnSel'); if (b) b.classList.toggle('on', on);
  if (on) toast('Drag across the trace to select an area. Hold at the edge to scroll further.');
}
// ---------- measure: drag between two points to read the time between them ----------
function valueAt(t) {                                  // signal value of the active channel at a time, when loaded
  const c = S.ch[S.active];
  if (!c || !c.data) return null;
  const two = c.kind !== 'raw', i = Math.round((t - c.t0) / c.dt - (two ? 0.5 : 0)), n = two ? c.data.length / 2 : c.data.length;
  return i >= 0 && i < n ? (two ? (c.data[2 * i] + c.data[2 * i + 1]) / 2 : c.data[i]) : null;
}
// a measurement is either across (time) or up-and-down (signal units), whichever way the drag mostly went
function laneV(y) { const L = lanes()[S.active], c = S.ch[S.active]; return L && c && c.hi > c.lo ? c.lo + (L.y + L.h - y) / L.h * (c.hi - c.lo) : null; }
function laneY(v) { const L = lanes()[S.active], c = S.ch[S.active]; return L.y + L.h - (v - c.lo) / (c.hi - c.lo || 1) * L.h; }
function rulerUp(r) { return r.va !== null && r.vb !== null && Math.abs(r.y1 - r.y) > Math.abs(r.x1 - r.x); }
function rulerText(r) {
  if (rulerUp(r)) return `${Math.abs(r.vb - r.va).toFixed(3)} ${S.rec.channels[S.active].unit || ''}`;
  const d = Math.abs(r.b - r.a);
  let s = d < 2 ? `${(d * 1000).toFixed(1)} ms` : d < 120 ? `${d.toFixed(2)} s` : fmtTime(d, 4000);
  if (d >= 0.05 && d < 2) s += `  =  ${(60 / d).toFixed(0)} bpm`;
  return s;
}
function setMeasMode(on) {
  if (on && S.selMode) setSelMode(false);
  S.measMode = on; plot.style.cursor = on ? 'ew-resize' : 'crosshair';
  const b = $('btnMeasure'); if (b) b.classList.toggle('on', on);
  if (on) toast('Measure: drag across for time, or up and down for voltage. Each drag adds a measurement; K or Esc to finish and clear.');
  S.rulers = [];
  invalidate();
}
const undo = () => queue(undoNow);
async function undoNow() {
  const ops = S.undo.pop();
  if (!ops) { toast('Nothing to undo'); return; }
  try {
    for (const o of ops.slice().reverse()) {
      if (o.op === 'bulk') { await api(`/api/rec/${S.rec.id}/marks/restore`, { json: { marks: o.marks } }); loadMarks(true); }
      else if (o.op === 'add') await apiDel(o.mark.id);
      else { const m = await apiAdd(o.mark.t, o.mark.label, o.mark.source, false); S.idMap.set(o.mark.id, m.id); }
    }
    toast('Undone'); refreshStats(); invalidate();
  } catch (e) { fail(e); }
}
async function jumpBeat(dir) {
  if (!S.rec) return;
  try {
    const r = await api(`/api/rec/${S.rec.id}/next?t=${S.cursorT}&dir=${dir}&${srcParam()}`);
    if (r.t === null) { toast(dir > 0 ? 'No later R peak (run Detect R first?)' : 'No earlier R peak'); return; }
    centerOn(r.t, Math.min(span(), 0.6));
  } catch (e) { fail(e); }
}
async function runDetect() {
  toast('Detecting R peaks ...');
  try {
    const r = await api(`/api/rec/${S.rec.id}/detect`, { json: { ch: S.active } });
    toast(`Found ${r.added} R peaks`);
    loadMarks(true); refreshStats(); loadHrStrip();
  } catch (e) { fail(e); }
}
async function runRemark() {
  const out = $('rmOut'), btn = $('rmRun'), whole = $('rmRange').value === 'all';
  const body = { ch: S.active, anchor: $('rmAnchor').value, polarity: +$('rmPol').value, jwave: false };
  if (!whole) { body.t0 = S.view.t0; body.t1 = S.view.t1; }
  btn.disabled = true;
  out.textContent = whole ? 'Working on the whole recording. A 24-hour recording takes a few minutes ...' : 'Working ...';
  try {
    const r = await api(`/api/rec/${S.rec.id}/remark`, { json: body });
    const pct = k => r.beats ? Math.round(100 * (r.marked[k] || 0) / r.beats) + '%' : '-';
    out.textContent = `${r.beats.toLocaleString()} beats. Marked: QRS onset ${pct('Q')}, S ${pct('S')}, QRS end ${pct('J')}, P ${pct('P')}, T ${pct('T')}. Waves too small to separate from noise are left unmarked.`;
    loadMarks(true); refreshStats(); loadHrStrip();
  } catch (e) { out.textContent = e.message; } finally { btn.disabled = false; }
}
// Auto-mark a small piece: the beat under the cursor, or everything on screen. Marks placed by hand are kept.
async function autoMark(what) {
  if (!S.rec) return;
  const body = { ch: S.active, anchor: 'existing', polarity: 0, jwave: false };
  if (what === 'beat') { body.t0 = S.cursorT - 0.4; body.t1 = S.cursorT + 0.4; body.beat = S.cursorT; }
  else {
    if (span() > 600) { toast('Zoom in to 10 minutes or less, or use "Whole recording" in the Auto-mark menu'); return; }
    body.t0 = S.view.t0; body.t1 = S.view.t1;
  }
  try {
    const r = await api(`/api/rec/${S.rec.id}/remark`, { json: body });
    const four = ['Pon', 'Q', 'J', 'Toff'], nm = k => LABELS.find(l => l.id === k).name;
    if (what === 'beat') {
      const got = four.filter(k => r.marked[k]), kept = four.filter(k => r.kept && r.kept[k]), miss = four.filter(k => !r.marked[k] && !(r.kept && r.kept[k]));
      toast((got.length ? `Marked this beat: ${got.map(nm).join(', ')}.` : 'Nothing new marked on this beat.')
        + (kept.length ? ` Your own ${kept.map(nm).join(', ')} kept.` : '')
        + (miss.length ? ` Not found (too small against the noise): ${miss.map(nm).join(', ')}.` : ''));
      S.flash = { t: r.t, start: performance.now() };          // show which beat was done, even if the marks did not move
    } else toast(`Marked ${r.beats} beat${r.beats === 1 ? '' : 's'} on screen${r.new_r ? ' (' + r.new_r + ' R peaks found first)' : ''}: P start on ${r.marked.Pon || 0}, QRS on ${r.marked.Q || 0}, T end on ${r.marked.Toff || 0}`);
    loadMarks(true); refreshStats(); S.winHr = null; loadWinHr();
  } catch (e) { fail(e); }
}
// The same, but with the models learned from the user's own hand marks (key I / Shift+I). C and W are untouched.
async function learnedMark(what) {
  if (!S.rec) return;
  const body = what === 'beat' ? { t0: S.cursorT - 0.4, t1: S.cursorT + 0.4, beat: S.cursorT } : { t0: S.view.t0, t1: S.view.t1 };
  if (what !== 'beat' && span() > 600) { toast('Zoom in to 10 minutes or less'); return; }
  try {
    const r = await api(`/api/rec/${S.rec.id}/learned`, { json: body });
    const nm = k => LABELS.find(l => l.id === k).name, got = r.labels.filter(k => r.marked[k]), kept = r.labels.filter(k => r.kept[k]);
    toast(what === 'beat'
      ? (got.length ? `Learned marks on this beat: ${got.map(nm).join(', ')}.` : 'Nothing new marked on this beat.') + (kept.length ? ` ${kept.map(k => nm(k) + ((r.gaps || []).includes(k) ? ' already there, left as it is' : ': your own kept')).join('; ')}.` : '')
      : `Learned marks on ${r.beats} beat${r.beats === 1 ? '' : 's'}: ${r.labels.map(k => nm(k) + ' on ' + (r.marked[k] || 0)).join(', ')}. C or W puts the rule-based marks back.`);
    if (what === 'beat' && r.t !== null) S.flash = { t: r.t, start: performance.now() };
    loadMarks(true); refreshStats(); S.winHr = null; loadWinHr();
  } catch (e) { fail(e); }
}
// Heart rate of what is on screen, shown beside the channel name
let winHrTimer = 0;
function loadWinHr() {
  clearTimeout(winHrTimer);
  winHrTimer = setTimeout(async () => {
    if (!S.rec) return;
    const t0 = S.view.t0, t1 = S.view.t1, gen = S.gen, key = `${S.rec.id}|${t0.toFixed(3)}|${t1.toFixed(3)}|${shownSrc()}`;
    if (S.winHr && S.winHr.key === key) return;
    let d = null;
    if (t1 - t0 <= 3600) { try { d = await api(`/api/rec/${S.rec.id}/winhr?t0=${t0}&t1=${t1}&${srcParam()}`); } catch (e) { d = null; } }
    else if (S.hrStrip) {                               // long stretches: from the heart-rate strip already loaded
      const h = S.hrStrip, v = h.HR_bpm.filter((x, i) => x !== null && (i + 1) * h.bin > t0 && i * h.bin < t1).sort((a, b) => a - b);
      if (v.length) d = { hr: v[v.length >> 1], lo: v[0], hi: v[v.length - 1], beats: null };
    }
    if (gen !== S.gen || t0 !== S.view.t0 || t1 !== S.view.t1) return;
    S.winHr = { key, d }; invalidate();
  }, 180);
}
function winHrText() {
  const w = S.winHr && S.winHr.d;
  if (!w || !w.hr) return w && w.beats !== undefined && w.beats !== null ? '   Heart rate: no beats marked here' : '';
  const rng = w.hi - w.lo >= 15 ? ` (${w.lo.toFixed(0)} to ${w.hi.toFixed(0)})` : '';
  return `   On screen: median heart rate ${w.hr.toFixed(0)} bpm${rng}${w.beats ? ', ' + w.beats + ' beats' : ''}`;
}
async function runPropagate() {
  toast('Propagating your marks to every beat ...');
  try {
    const r = await api(`/api/rec/${S.rec.id}/propagate`, { json: {} });
    const n = Object.values(r).reduce((a, v) => a + v.added, 0);
    toast(`Added ${n} marks from ${Math.max(...Object.values(r).map(v => v.examples))} example beat(s)`);
    loadMarks(true); refreshStats();
  } catch (e) { fail(e); }
}

// ---------- measurements panel ----------
const METRICS = [
  ['HR_bpm', 'Heart rate', 'bpm'], ['RR_ms', 'RR interval', 'ms'], ['PR_ms', 'PR', 'ms'], ['QRS_ms', 'QRS', 'ms'],
  ['QT_ms', 'QT', 'ms'], ['QTc_ms', 'QTc', 'ms'],
];
const COLS = [['best', 'Best available'], ['manual', 'By hand'], ['auto', 'Ours'], ['ponemah', 'Ponemah']];
const PANEL = { range: 'view', seq: 0, last: {}, key: '' };   // the window on screen by default: quick. The whole recording only when asked for
function panelStatus(state, text) {
  const el = $('panelStatus');
  if (el) { el.className = 'status ' + state; el.querySelector('span').textContent = text; }
}
async function renderPanel() {
  if (!S.rec) return;
  const body = $('panelBody'), rec = S.rec, seq = ++PANEL.seq;
  const view = PANEL.range === 'view';
  const t0 = view ? S.view.t0 : null, t1 = view ? S.view.t1 : null;
  const key = rec.id + '|' + PANEL.range;
  if (key !== PANEL.key) { PANEL.last = {}; PANEL.key = key; }
  if (!$('panelStatus')) body.innerHTML = '<div id="panelStatus" class="status busy"><i></i><span></span></div>';
  panelStatus('busy', 'Recalculating ...');
  try {
    const q = '?' + (view ? `t0=${t0}&t1=${t1}` : '') + skipQ();
    const s = await api(`/api/rec/${rec.id}/measurements${q}`);
    const st = S.stats || (view ? null : await api(`/api/rec/${rec.id}/stats`));   // counting every mark is slow: not needed for the window
    const saved = await api('/api/analyses');
    if (seq !== PANEL.seq || rec !== S.rec) return;     // a newer request has replaced this one
    S.stats = st;
    const cd = new Date(s.computed * 1000), today = cd.toDateString() === new Date().toDateString();
    const when = (today ? '' : cd.toLocaleDateString() + ' ') + cd.toLocaleTimeString() + (s.from_file ? ' (stored result, reopened)' : '');
    const rangeTxt = view ? `${fmtTime(t0, 1)} to ${fmtTime(t1, 1)} (what is on screen)` : `whole recording, ${fmtTime(s.recording.duration, 4000)}`;
    let h = `<div class="who"><div class="name">${esc(s.recording.name)}</div>
      <div class="dim">${s.recording.start ? 'Recorded ' + esc(s.recording.start) : 'No recording date'}</div></div>
      <div class="seg"><button data-r="view" class="${view ? 'on' : ''}">What is on screen</button><button data-r="all" class="${view ? '' : 'on'}" title="Calculated when you click here, then stored. A 24-hour recording can take a minute the first time or after marks change.">Whole recording</button></div>
      <div class="dim">Range: ${rangeTxt}</div>${s.noise ? `<div class="dim">Noisy stretches (${s.noise.pct}% of the recording, shaded red) are left out of these numbers. Switch under More.</div>` : ''}
      <div id="panelStatus" class="status ok"><i></i><span>Up to date. Calculated at ${when} from the marks stored now.</span></div>
      <h4>Intervals (median, with number of beats)</h4><table class="cmp"><tr><th></th>`;
    for (const [, name] of COLS) h += `<th>${name}</th>`;
    h += '</tr>';
    const now = {};
    for (const [k, name, unit] of METRICS) {
      h += `<tr><td>${name}<small>${unit}</small></td>`;
      for (const [c] of COLS) {
        const m = (s.columns[c].metrics || {})[k];
        const val = m && m.n ? m.median.toFixed(1) : '';
        const id = c + k, sig = val + '/' + (m ? m.n : 0);
        now[id] = sig;
        const changed = PANEL.last[id] !== undefined && PANEL.last[id] !== sig;
        h += val ? `<td class="${changed ? 'changed' : ''}">${val}<small>${m.n.toLocaleString()}</small></td>` : `<td class="none ${changed ? 'changed' : ''}">-</td>`;
      }
      h += '</tr>';
    }
    PANEL.last = now;
    h += `</table><div class="dim note"><b>Best available</b> takes, beat by beat, the mark you placed by hand if there is one, otherwise ours (Auto-mark), otherwise Ponemah's. The other columns use one set of marks only. A dash means that set has no marks for that interval. Cells that changed since the last calculation are highlighted.</div>
      <div class="dim note">PR = P onset to QRS onset. QRS = QRS onset to QRS end. QT = QRS onset to T end. QTc = QT / sqrt(RR/100).</div>
      <h4>Marks stored for this animal (whole recording)</h4>`;
    if (!st) h += '<div class="row"><button id="panelCount">Count the marks</button></div><table hidden>';
    else h += '<table><tr><th></th><th>Manual</th><th>Ours</th><th>Ponemah</th></tr>';
    if (st) for (const l of LABELS) h += `<tr><td style="color:${COLOR[l.id]}">${l.name}</td><td>${st[l.id].manual.toLocaleString()}</td><td>${st[l.id].auto.toLocaleString()}</td><td>${(st[l.id].ponemah || 0).toLocaleString()}</td></tr>`;
    h += `</table><div class="row"><button id="panelRefresh">Recalculate now</button><button id="clearAuto">Clear our marks</button></div>
      <h4>Keep these numbers</h4>
      <div class="dim note">Marks are saved automatically as you work. Saving a result keeps the numbers above as they are now, so you can compare animals or stretches later.</div>
      <div class="row"><input type="text" id="saveName" maxlength="120" placeholder="Name, for example: baseline, dark phase"><button id="saveGo" class="accent">Save result</button></div>
      <div class="row"><select id="csvSrc"><option value="">Every beat: best available</option><option value="manual">Every beat: by hand only</option><option value="auto">Every beat: ours only</option><option value="ponemah">Every beat: Ponemah only</option></select><button id="csvGo">Download CSV</button></div>
      <h4>Saved results (all animals, best available marks)</h4>`;
    if (!saved.length) h += '<div class="dim note">Nothing saved yet.</div>';
    else {
      const v = (a, k) => { const m = a.columns.best.metrics[k]; return m && m.n ? m.median.toFixed(1) : '-'; };
      h += '<table class="saved"><tr><th></th><th>HR</th><th>PR</th><th>QRS</th><th>QT</th><th>QTc</th><th></th></tr>';
      for (const a of saved) {
        const rg = a.t0 === null ? 'whole recording' : `${fmtTime(a.t0, 100)} to ${fmtTime(a.t1, 100)}`;
        h += `<tr><td>${esc(a.name)}<small>${esc(a.rec_name)}, ${rg}</small><small>saved ${new Date(a.created * 1000).toLocaleString()}</small></td>
          <td>${v(a, 'HR_bpm')}</td><td>${v(a, 'PR_ms')}</td><td>${v(a, 'QRS_ms')}</td><td>${v(a, 'QT_ms')}</td><td>${v(a, 'QTc_ms')}</td>
          <td><button data-del="${a.id}" title="Delete this saved result">x</button></td></tr>`;
      }
      h += '</table><div class="row"><button id="savedCsv">Download saved results (CSV, all columns)</button></div>';
    }
    body.innerHTML = h;
    for (const b of body.querySelectorAll('.seg button')) b.onclick = () => { PANEL.range = b.dataset.r; renderPanel(); };
    $('panelRefresh').onclick = renderPanel;
    if ($('panelCount')) $('panelCount').onclick = async () => { $('panelCount').disabled = true; $('panelCount').textContent = 'Counting ...'; try { S.stats = await api(`/api/rec/${rec.id}/stats`); renderPanel(); } catch (e) { fail(e); } };
    $('csvGo').onclick = () => {
      const p = new URLSearchParams();
      if ($('csvSrc').value) p.set('sources', $('csvSrc').value);
      if (view) { p.set('t0', t0); p.set('t1', t1); }
      if (NOISE.on) p.set('skip', '1');
      location.href = `/api/rec/${rec.id}/measurements.csv?${p}`;
    };
    $('saveGo').onclick = async () => {
      $('saveGo').disabled = true;
      try {
        await api(`/api/rec/${rec.id}/analyses`, { json: { name: $('saveName').value, t0, t1 } });
        toast('Result saved'); renderPanel();
      } catch (e) { fail(e); $('saveGo').disabled = false; }
    };
    $('saveName').addEventListener('keydown', e => { if (e.key === 'Enter') $('saveGo').click(); });
    if ($('savedCsv')) $('savedCsv').onclick = () => { location.href = '/api/analyses.csv'; };
    for (const b of body.querySelectorAll('button[data-del]')) b.onclick = async () => {
      try { await api(`/api/analyses/${b.dataset.del}`, { method: 'DELETE' }); renderPanel(); } catch (e) { fail(e); }
    };
    $('clearAuto').onclick = async () => {
      try { const r = await api(`/api/rec/${rec.id}/clear-auto`, { json: {} }); toast(`Removed ${r.removed.toLocaleString()} of our marks`); loadMarks(true); refreshStats(); loadHrStrip(); }
      catch (e) { fail(e); }
    };
  } catch (e) { if (seq === PANEL.seq) panelStatus('err', e.message); }
}
let panelTimer;
function panelViewChanged() {
  if ($('panel').hidden || PANEL.range !== 'view') return;
  panelStatus('busy', 'View moved. Recalculating ...');
  clearTimeout(panelTimer); panelTimer = setTimeout(renderPanel, 250);
}
function togglePanel(show) {
  const p = $('panel');
  p.hidden = show === undefined ? !p.hidden : !show;
  if (!p.hidden) { $('evPanel').hidden = true; renderPanel(); }
}

// ---------- rhythm events (possible arrhythmias) ----------
const EV = { pick: 'usual', data: null, seq: 0, types: null, level: (() => { try { return localStorage.getItem('evLevel') || 'balanced'; } catch (e) { return 'balanced'; } })(), showRemoved: false, cur: -1, shown: [] };
const EVCOL = { altqrs: '#7c3aed', vrun: '#b0005a', bigeminy: '#c2410c', couplet: '#a16207', pvc: '#db2777', vbeat: '#6b7280', avblock: '#0e7490', af: '#4d7c0f', pause: '#d7263d', early: '#e07b00', run: '#7b2fbf', irregular: '#1d4ed8', gap: '#8c98a6', other: '#0a7f6b' };
const EVGROUPS = [['Ventricular', ['altqrs', 'vrun', 'bigeminy', 'couplet', 'pvc'], '#b0005a'], ['Pauses and block', ['pause', 'avblock'], '#d7263d'],
  ['Atrial and fast', ['af', 'early', 'run'], '#e07b00'], ['Unsure', ['vbeat', 'irregular', 'gap', 'other'], '#6b7280']];
const EVTYPES = ['altqrs', 'vrun', 'bigeminy', 'couplet', 'pvc', 'vbeat', 'avblock', 'pause', 'af', 'early', 'run', 'irregular', 'gap', 'other'];
const FLAG = { missed: 'looks like a beat the detector missed', false: 'looks like a false R mark', noisy: 'noisy signal', burst: 'artefact: spikes too close together to be heartbeats' };
function evDetail(e) {
  if (e.verdict === 'added') return 'added by you' + (e.t1 > e.t ? `, ${((e.t1 - e.t) * 1000).toFixed(0)} ms` : '') + (e.note ? ` - ${e.note}` : '');
  const d = e.type === 'pause' ? `${e.rr.toFixed(0)} ms between beats, ${e.exp.toFixed(0)} expected`
    : e.type === 'early' ? `came after ${e.rr.toFixed(0)} ms, ${e.exp.toFixed(0)} expected`
    : e.type === 'vrun' ? `${e.beats} wide beats in a row at ${(60000 / e.rr).toFixed(0)} bpm${e.form ? ', ' + e.form : ''}`
    : e.type === 'couplet' ? `two wide beats in a row, ${e.rr.toFixed(0)} ms apart`
    : e.type === 'bigeminy' ? `every second beat a PVC, ${e.beats} times in a row`
    : e.type === 'altqrs' ? `${e.secs.toFixed(1)} s, ${e.beats} beats at ${(60000 / e.rr).toFixed(0)} per minute; ${e.pattern === 'bidirectional' ? 'both shapes wide, evenly spaced: bidirectional VT pattern' : e.pattern === 'bigeminy' ? 'every second beat wide, coupled: bigeminy pattern' : 'cause unclear'}`
    : e.type === 'pvc' ? `wide QRS (${e.pv ? e.pv.width.toFixed(0) + ' ms, normal ' + e.pv.width_n.toFixed(0) : 'unlike the normal beats'}); came after ${e.rr.toFixed(0)} ms, ${e.exp.toFixed(0)} expected${e.pv && e.pv.family ? '; shape seen ' + e.pv.family + ' times' : ''}`
    : e.type === 'vbeat' ? `${e.beats > 1 ? e.beats + ' beats in a row with a ' : ''}QRS unlike the normal beats; came after ${e.rr.toFixed(0)} ms, ${e.exp.toFixed(0)} expected`
    : e.type === 'avblock' ? `${e.np} P wave${e.np > 1 ? 's' : ''} with no QRS${e.block ? ', ' + e.block : ''}; ${e.rr.toFixed(0)} ms between beats, ${e.exp.toFixed(0)} expected`
    : e.type === 'af' ? `${e.beats} beats, ${(e.t1 - e.t).toFixed(1)} s, irregular with no P wave`
    : e.type === 'run' ? `${e.beats} beats at ${(60000 / e.rr).toFixed(0)} bpm, was ${(60000 / e.exp).toFixed(0)}`
    : e.type === 'irregular' ? `${e.beats} beats, ${(e.t1 - e.t).toFixed(1)} s`
    : `${(e.rr / 1000).toFixed(1)} s without a beat mark`;
  const shape = e.shape === undefined ? '' : e.shape >= 0.9 ? '; QRS looks like the normal beats' : e.shape >= 0.75 ? '; QRS shape slightly different' : '; QRS shape DIFFERENT from normal beats';
  return d + shape + (e.flag ? ` - ${FLAG[e.flag]}` : '');
}
// your verdict wins over the automatic check: confirmed events always show, removed ones only on request
function evVisible(e) {
  if (e.verdict === 'reject') return EV.showRemoved;
  if (e.verdict || EV.level === 'all') return true;
  const lv = (EV.data && EV.data.levels) || { strict: 90, balanced: 70 };
  // an event the automatic checks never looked at (too many candidates) is not shown as if it had passed them
  const unchecked = EV.data && EV.data.checked === false;
  return (e.conf === undefined ? (unchecked ? 50 : e.flag ? 40 : 100) : e.conf) >= lv[EV.level];
}
async function evLabel(e, verdict) {
  try {
    await api(`/api/rec/${S.rec.id}/events/label`, { json: { t: e.t, t1: e.t1, type: e.type, verdict } });
    if (e.verdict === 'added' && !verdict) { EV.data.events.splice(EV.data.events.indexOf(e), 1); EV.cur = Math.min(EV.cur, evFiltered().length - 1); }
    else if (verdict) e.verdict = verdict; else delete e.verdict;
    const list = evFiltered();
    if (verdict === 'real' && EV.cur < list.length - 1) gotoEvent(EV.cur + 1);            // move on to the next one to review
    else if (list.length && EV.cur >= 0) gotoEvent(Math.min(EV.cur, list.length - 1));
    else renderEvents();
    invalidate();
  } catch (err) { fail(err); }
}
async function evAdd() {
  const r = selRange(), t = r ? r[0] : S.cursorT, t1 = r ? r[1] : S.cursorT, type = $('evAddType').value;
  try {
    await api(`/api/rec/${S.rec.id}/events/label`, { json: { t, t1, type, verdict: 'added', note: $('evAddNote').value } });
    clearSel(); EV.types.add(type);
    EV.data = await api(`/api/rec/${S.rec.id}/events`);
    EV.cur = evFiltered().findIndex(e => e.verdict === 'added' && e.type === type && Math.abs(e.t - t) < 0.001);
    toast('Event added'); renderEvents(); invalidate();
  } catch (err) { fail(err); }
}
function evFiltered() {
  const d = EV.data;
  return d ? d.events.filter(e => EV.types.has(e.type) && evVisible(e)) : [];
}
async function loadEvents() {
  const rec = S.rec, seq = ++EV.seq, body = $('evBody');
  body.innerHTML = '<div class="status busy"><i></i><span>Checking every beat ... this can take up to a minute on a 24-hour recording the first time.</span></div>';
  try {
    const d = await api(`/api/rec/${rec.id}/events`);
    if (seq !== EV.seq || rec !== S.rec) return;
    EV.data = d; EV.cur = -1;
    if (!EV.types) EV.types = new Set(['altqrs', 'vrun', 'bigeminy', 'couplet', 'pvc', 'avblock', 'af', 'pause', 'early', 'run']);
    renderEvents(); invalidate();
  } catch (e) { if (seq === EV.seq) body.innerHTML = `<div class="status err"><i></i><span>${esc(e.message)}</span></div>`; }
}
function renderEvents() {
  const d = EV.data, body = $('evBody');
  if (!d) return;
  if (d.beats < 30) { body.innerHTML = '<div class="status err"><i></i><span>No beats are marked in this recording yet. Run Auto-mark first.</span></div>'; return; }
  const list = EV.shown = evFiltered();
  let h = `<div class="who"><div class="name">${esc(S.rec.name)}</div><div class="dim">${d.beats.toLocaleString()} beats checked. These are places to look at, not diagnoses.</div></div><div class="chips">`;
  const count = {}, nReal = d.events.filter(e => e.verdict === 'real' || e.verdict === 'added').length, nRej = d.events.filter(e => e.verdict === 'reject').length;
  for (const e of d.events) if (evVisible(e)) count[e.type] = (count[e.type] || 0) + 1;
  // one drop-down instead of a row of chips: everything, a group, or a single kind
  const total = k => k.reduce((t, x) => t + (count[x] || 0), 0);
  const usual = EVGROUPS.slice(0, 3).flatMap(g => g[1]);
  h += `<label class="evshow">Show <select id="evShow"><option value="usual">All arrhythmias (${total(usual).toLocaleString()})</option>`
    + EVGROUPS.map(g => `<option value="g:${g[0]}">${g[0]} (${total(g[1]).toLocaleString()})</option>`).join('')
    + '<optgroup label="One kind only">' + EVTYPES.filter(k => count[k]).map(k => `<option value="k:${k}">${d.names[k]} (${count[k].toLocaleString()})</option>`).join('') + '</optgroup></select></label>';
  const cur = list[EV.cur];
  h += `</div><label class="dim" style="display:block">How much to list: <select id="evLevel"><option value="strict">Strict: only events that pass every check</option><option value="balanced">Balanced: hide likely artefacts</option><option value="all">Everything found, artefacts included</option></select></label>
    <label class="dim" style="display:block"><input type="checkbox" id="evRem" ${EV.showRemoved ? 'checked' : ''}> show the ${nRej.toLocaleString()} you removed</label>
    <div class="dim note">Your review so far: ${nReal.toLocaleString()} confirmed or added, ${nRej.toLocaleString()} removed.</div>
    <div class="row"><button id="evPrev">Previous [</button><button id="evNext" class="accent">Next ]</button><span class="dim" id="evPos" style="align-self:center"></span></div>
    <div class="row evgo"><label for="evGoN">Go to event number</label><input type="number" id="evGoN" min="1" max="${evFiltered().length}" placeholder="1 to ${evFiltered().length.toLocaleString()}"><button id="evGoBtn" class="accent">Go</button></div>`;
  h += '\u0001LIST\u0001';
  if (cur) {
    h += `<div class="status ${cur.verdict === 'reject' ? 'err' : cur.verdict ? 'ok' : ''}" style="flex-wrap:wrap"><i style="background:${EVCOL[cur.type]}"></i><span style="flex:1 0 60%"><b>${d.names[cur.type]}</b> at ${fmtTime(cur.t, 100)}: ${esc(evDetail(cur))}${cur.verdict === 'real' ? '. You confirmed this.' : cur.verdict === 'reject' ? '. You removed this.' : ''}${cur.conf === undefined || cur.verdict === 'added' ? '' : `<br><b>Confidence ${cur.conf} of 100</b>`}${(cur.checks || []).map(c => `<br>${c[0] ? '\u2713' : '\u2717'} ${esc(c[1])}`).join('')}</span>`
      + (cur.verdict === 'added' ? '<button id="evClear" class="danger">Delete this added event</button>'
        : `<button id="evYes" class="accent">Real: keep</button><button id="evNo" class="danger">Not an arrhythmia: remove</button>${cur.verdict ? '<button id="evClear">Undo my choice</button>' : ''}`) + '</div>';
  }
  h += `<h4>Add one the list missed</h4><div class="dim note">Put the cursor on it, or select the area (A, then drag), then:</div>
    <div class="row"><select id="evAddType">${EVTYPES.filter(k => k !== 'gap').map(k => `<option value="${k}">${d.names[k]}</option>`).join('')}</select><input type="text" id="evAddNote" maxlength="200" placeholder="Note (optional)"><button id="evAdd">Add here</button></div>
`;
  let lh = `<div id="evList">`;
  const max = 600, from = Math.max(0, Math.min(EV.cur - 100, list.length - max));
  if (!list.length) lh += '<div class="dim note">Nothing of the selected kinds was found.</div>';
  if (from > 0) lh += `<div class="dim note">${from.toLocaleString()} earlier events not listed; use Previous.</div>`;
  list.slice(from, from + max).forEach((e, j) => {
    const i = from + j;
    const tag = e.verdict === 'real' ? ' \u2713' : e.verdict === 'added' ? ' +' : e.verdict === 'reject' ? ' (removed)' : '';
    lh += `<div class="ev ${(e.flag && !e.verdict) || e.verdict === 'reject' ? 'flagged' : ''} ${i === EV.cur ? 'cur' : ''}" data-i="${i}" style="border-left-color:${i === EV.cur ? '' : EVCOL[e.type]}"><span class="tm">${fmtTime(e.t, 100)}</span><b>${d.names[e.type]}${tag}</b><small>${esc(evDetail(e))}</small></div>`;
  });
  if (from + max < list.length) lh += `<div class="dim note">${(list.length - from - max).toLocaleString()} later events not listed; use Next.</div>`;
  lh += '</div>';
  const lo = Object.entries(d.left_out || {}).filter(x => x[1] > 0);
  if (lo.length) h += `<div class="dim note">This recording has more findings than can be checked one by one. Left out, from the end of the recording backwards: ${lo.map(([k, n]) => n.toLocaleString() + ' x ' + (d.names[k] || k)).join(', ')}. Everything else is checked and scored as usual.</div>`;
  h += `<div class="dim note">Beyond timing, three things are read from the signal itself. <b>Ventricular beats</b>: every QRS is compared with the normal QRS of the two minutes around it; wide, unlike ones that change the timing are listed as single beats (PVCs), couplets, bigeminy and runs, and a run is called monomorphic, polymorphic or bidirectional (the CPVT pattern). <b>AV block</b>: in each pause the normal P wave is searched for; a P wave with no QRS after it is AV block, none is a sinus pause. <b>Atrial fibrillation</b>: an irregular stretch counts only if the intervals vary at random and averaging the beats leaves no P wave. </div><div class="dim note">How they are found: each beat-to-beat interval is compared with the median of the 11 around it. Pause: at least ${d.rules.pause} times longer. Early beat: at most ${d.rules.early} times as long, followed by a longer one. Fast run: ${d.rules.run_min} or more beats in a row at least ${Math.round((1 / d.rules.run - 1) * 100)}% faster than the surrounding 100 beats, starting suddenly from one beat to the next (a gradual speeding-up is normal and is not listed). Irregular stretch: intervals keep changing beat to beat. Before an early beat or fast run is listed it is checked for artefact: if it sits in a cluster of large spikes less than 30 ms apart (too fast for heart muscle to re-activate), it is set aside. Each event also reports its QRS shape against the normal beats, any oversized spike, and whether the animal was moving.</div><div class="row"><button id="evCsv">Download events and my verdicts (CSV)</button></div>`;
  // keep the list where it is: the row that was clicked stays under the pointer, a row reached by Next / Go is brought into view
  const oldList = $('evList'), oldRow = oldList && oldList.querySelector(`.ev[data-i="${EV.cur}"]`);
  const keep = oldRow ? oldRow.offsetTop - oldList.scrollTop : null, panelTop = $('evPanel').scrollTop;
  body.innerHTML = h.replace('\u0001LIST\u0001', lh);
  const newList = $('evList'), newRow = newList.querySelector('.ev.cur');
  if (newRow) {
    const top = newRow.offsetTop, bottom = top + newRow.offsetHeight, H = newList.clientHeight;
    let st = keep !== null && keep > -newRow.offsetHeight && keep < H ? top - keep : top - H / 3;
    if (top < st) st = top;                              // never leave the chosen row cut off
    if (bottom > st + H) st = bottom - H;
    newList.scrollTop = st;
  }
  $('evPanel').scrollTop = panelTop;
  $('evPos').textContent = list.length ? `${EV.cur >= 0 ? EV.cur + 1 : '-'} of ${list.length.toLocaleString()}` : '';
  if ([...$('evShow').options].some(o => o.value === EV.pick)) $('evShow').value = EV.pick; else { EV.pick = 'usual'; EV.types = new Set(usual); }
  $('evShow').onchange = e => {
    const v = EV.pick = e.target.value;
    EV.types = new Set(v === 'usual' ? usual : v.startsWith('g:') ? EVGROUPS.find(g => g[0] === v.slice(2))[1] : [v.slice(2)]);
    EV.cur = -1; renderEvents(); invalidate(); };
  $('evLevel').value = EV.level;
  $('evLevel').onchange = e => { EV.level = e.target.value; try { localStorage.setItem('evLevel', EV.level); } catch (x) { /* private mode */ } EV.cur = -1; renderEvents(); invalidate(); };
  $('evRem').onchange = e => { EV.showRemoved = e.target.checked; EV.cur = -1; renderEvents(); invalidate(); };
  if ($('evYes')) { $('evYes').onclick = () => evLabel(cur, 'real'); $('evNo').onclick = () => evLabel(cur, 'reject'); }
  if ($('evClear')) $('evClear').onclick = () => evLabel(cur, null);
  $('evAdd').onclick = evAdd; $('evCsv').onclick = () => { location.href = `/api/rec/${S.rec.id}/events.csv`; };
  $('evPrev').onclick = () => stepEvent(-1); $('evNext').onclick = () => stepEvent(1);
  const evGo = () => { const n = parseInt($('evGoN').value, 10), list = EV.shown = evFiltered(); if (!n) return; if (n < 1 || n > list.length) { toast(`The list has ${list.length.toLocaleString()} events (of the kinds switched on)`); return; } gotoEvent(n - 1); };
  $('evGoBtn').onclick = evGo;
  $('evGoN').onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter') evGo(); };
  for (const el of body.querySelectorAll('.ev')) el.onclick = () => gotoEvent(+el.dataset.i);
  EV.scroll = false;
}
function gotoEvent(i) {
  const e = EV.shown[i];
  if (!e) return;
  EV.cur = i;
  const mid = (e.t + Math.min(e.t1, e.t + 3)) / 2, need = Math.min(e.t1, e.t + 3) - e.t;
  // keep the event in the part of the trace that the panel does not cover
  const sp = Math.max(need + 12 * e.exp / 1000, 1.2), free = Math.max(0.3, 1 - $('evPanel').offsetWidth / S.W);
  S.cursorT = e.t; setView(mid - sp * free / 2, mid - sp * free / 2 + sp);
  renderEvents();
}
function stepEvent(dir) {
  if (!EV.data) { toggleEvents(true); return; }
  const list = EV.shown = evFiltered();
  if (!list.length) { toast('No events of the selected kinds'); return; }
  let i = EV.cur + dir;
  if (EV.cur < 0) { const c = (S.view.t0 + S.view.t1) / 2; i = dir > 0 ? list.findIndex(e => e.t > c) : list.length - 1 - list.slice().reverse().findIndex(e => e.t < c); if (i < 0 || i >= list.length) i = dir > 0 ? 0 : list.length - 1; }
  if (i < 0 || i >= list.length) { toast(dir > 0 ? 'That was the last event' : 'That was the first event'); return; }
  gotoEvent(i);
}
function toggleEvents(show) {
  const p = $('evPanel');
  p.hidden = show === undefined ? !p.hidden : !show;
  if (!p.hidden) { togglePanel(false); if (!EV.data) loadEvents(); else renderEvents(); }
  invalidate();
}

// ---------- a tab left open across an update keeps running the old page: say so ----------
let PAGE_VERSION = null;
async function checkVersion() {
  try {
    const v = (await api('/api/version')).version;
    if (PAGE_VERSION === null) PAGE_VERSION = v;
    else if (v !== PAGE_VERSION && !$('newVer')) {
      const b = document.createElement('div'); b.id = 'newVer';
      b.innerHTML = `The program was updated to version ${esc(v)}. <button class="accent">Reload this page</button> to get the new features.`;
      b.querySelector('button').onclick = () => location.reload();
      document.body.appendChild(b);
    }
  } catch (e) { /* program not running just now */ }
}
checkVersion(); setInterval(checkVersion, 20000); window.addEventListener('focus', checkVersion);

// ---------- jump box: a time, or the number of an event in the Arrhythmias list ----------
// Times read the way the time axis writes them: 19:30 is 19 min 30 s, 2:05:10 is 2 h 5 min 10 s.
function readJump(text) {
  const s = text.trim().toLowerCase().replace(/\s+/g, ' ');
  if (!s) return null;
  let m = s.match(/^(?:#|e|ev|event)\s*(\d+)$/) || (!$('evPanel').hidden && s.match(/^(\d+)$/));
  if (m) return { ev: +m[1] };
  let t = null;
  if ((m = s.match(/^(\d+):(\d{1,2}):(\d{1,2}(?:\.\d+)?)$/))) t = +m[1] * 3600 + +m[2] * 60 + +m[3];
  else if ((m = s.match(/^(\d+):(\d{1,2}(?:\.\d+)?)$/))) t = +m[1] * 60 + +m[2];
  else if ((m = s.match(/^(?:(\d+(?:\.\d+)?) ?h)? ?(?:(\d+(?:\.\d+)?) ?m(?:in)?)? ?(?:(\d+(?:\.\d+)?) ?s(?:ec)?)?$/)) && (m[1] || m[2] || m[3])) t = (+m[1] || 0) * 3600 + (+m[2] || 0) * 60 + (+m[3] || 0);
  else if ((m = s.match(/^(\d+(?:\.\d+)?)$/))) t = +m[1];                 // a bare number, panel closed: seconds
  return t === null ? { bad: true } : { t };
}
function sayTime(t) {
  const h = Math.floor(t / 3600), m = Math.floor(t % 3600 / 60), s = +(t % 60).toFixed(2);
  return [h ? h + ' h' : '', h || m ? m + ' min' : '', s + ' s'].filter(Boolean).join(' ');
}
function jumpSay() {
  const box = $('jumpBox'), says = $('jumpSays'), j = S.rec ? readJump(box.value) : null;
  says.hidden = !j;
  if (!j) return;
  if (j.bad) says.textContent = 'Not understood. Try 19:30, 2:05:10, 2h, 90m, or #500';
  else if (j.ev !== undefined) {
    const list = EV.data ? evFiltered() : null, e = list && list[j.ev - 1];
    says.textContent = !list ? `Enter opens Arrhythmias and goes to event ${j.ev}` : !e ? `The list has ${list.length.toLocaleString()} events (of the kinds switched on)`
      : `Enter: event ${j.ev.toLocaleString()} of ${list.length.toLocaleString()}, ${EV.data.names[e.type]} at ${fmtTime(e.t, 100)}`;
  } else says.textContent = j.t > dur() ? `The recording is only ${sayTime(dur())} long` : `Enter: ${sayTime(j.t)} into the recording`;
}
async function jumpGo() {
  const box = $('jumpBox'), j = S.rec ? readJump(box.value) : null;
  if (!j || j.bad) return;
  if (j.ev !== undefined) {
    if (!EV.data) { toggleEvents(true); for (let i = 0; i < 1200 && !EV.data && !$('evPanel').hidden; i++) await new Promise(r => setTimeout(r, 250)); }
    else if ($('evPanel').hidden) toggleEvents(true);
    const list = EV.data ? (EV.shown = evFiltered()) : [];
    if (!list[j.ev - 1]) { toast(list.length ? `The list has ${list.length.toLocaleString()} events (of the kinds switched on)` : 'No events to go to'); return; }
    gotoEvent(j.ev - 1);
  } else {
    if (j.t > dur()) { toast(`The recording is only ${sayTime(dur())} long`); return; }
    centerOn(j.t, Math.min(span(), 10));
    toast(`At ${sayTime(j.t)}`);
  }
  box.value = ''; $('jumpSays').hidden = true; box.blur();
}
$('jumpBox').oninput = jumpSay;
$('jumpBox').onfocus = jumpSay;
$('jumpBox').onblur = () => setTimeout(() => { $('jumpSays').hidden = true; }, 150);
$('jumpBox').onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter') jumpGo(); else if (e.key === 'Escape') { e.target.value = ''; e.target.blur(); } };

// ---------- rhythm events entered by hand: D (or "+ Event"), then the number of the kind ----------
const MY = { list: [], last: null, range: null };
const MYNAMES = { altqrs: 'Alternating QRS / bidirectional', pvc: 'Ventricular beat (PVC)', couplet: 'Ventricular couplet', bigeminy: 'Bigeminy', vrun: 'Ventricular run (VT)', avblock: 'AV block',
  pause: 'Pause / dropped beat', af: 'Atrial fibrillation', early: 'Early beat (atrial)', run: 'Fast run (SVT)', other: 'Other' };
const MYTYPES = Object.keys(MYNAMES);
async function loadMine() {
  const rec = S.rec;
  try { const d = await api(`/api/rec/${rec.id}/events/mine`); if (rec === S.rec) { MY.list = d.events; invalidate(); } } catch (e) { /* an older program: nothing to show */ }
}
const MYWORDS = { altqrs: 'alternating alt bidirectional bvt bdvt alternans', pvc: 'pvc vpc vpb ventricular beat premature ectopic', couplet: 'couplet pair', bigeminy: 'bigeminy bigeminal', vrun: 'vt vtach ventricular run tachycardia nsvt salvo triplet',
  avblock: 'av block avb heart block wenckebach mobitz dropped p', pause: 'pause dropped beat sinus arrest', af: 'af afib atrial fibrillation', early: 'early pac apc atrial premature', run: 'fast run svt supraventricular tachycardia', other: 'other' };
function closeQuick() { const q = $('evQuick'); if (q) q.hidden = true; MY.range = null; }
// what was typed -> [kind, note]. "pvc" -> PVC; "vt, after pause" -> VT with a note; anything unknown -> Other, with the text kept as the note
function readTyped(text) {
  const raw = text.trim(); if (!raw) return null;
  const cut = raw.search(/[,;:]/), head = (cut < 0 ? raw : raw.slice(0, cut)).trim().toLowerCase(), tail = cut < 0 ? '' : raw.slice(cut + 1).trim();
  if (/^[0-9]$/.test(head)) return [MYTYPES[(+head + 9) % 10], tail];
  let best = null, score = 0;
  for (const k of MYTYPES) {
    const words = (MYNAMES[k] + ' ' + MYWORDS[k]).toLowerCase(), list = words.split(/[^a-z]+/);
    const sc = list.includes(head) ? 3 : list.some(w => w.startsWith(head)) ? 2 : head.length > 2 && words.includes(head) ? 1 : 0;
    if (sc > score) { best = k; score = sc; }
  }
  return best && best !== 'other' ? [best, tail] : ['other', raw];
}
function openQuick() {
  if (!S.rec) return;
  const r = selRange(), q = $('evQuick');
  MY.range = r && r[1] > r[0] ? [r[0], r[1]] : [S.cursorT, S.cursorT];
  const [t0, t1] = MY.range, d = t1 - t0;
  const where = d > 0 ? `the selected ${d < 1 ? (d * 1000).toFixed(0) + ' ms' : d.toFixed(2) + ' s'} from ${fmtTime(t0, 100)}` : `the cursor (${fmtTime(t0, 100)})`;
  const here = MY.list.filter(e => e.t <= t1 + 0.05 && e.t1 >= t0 - 0.05);
  q.innerHTML = `<div class="qh"><b>Rhythm event at ${where}</b><button id="qxClose" title="Esc">&times;</button></div>
    <input type="text" id="qxText" maxlength="200" autocomplete="off" placeholder="Type what it is and press Enter: pvc, vt, av block, pause ... or your own words">
    <div id="qxSays" class="dim"></div>
    <div class="qgrid">${MYTYPES.map(k => `<button data-k="${k}" class="${k === MY.last ? 'last' : ''}" style="border-left-color:${EVCOL[k]}">${MYNAMES[k]}</button>`).join('')}</div>
    ${here.map((e, i) => `<div class="qhere"><span>Already entered here: <b>${MYNAMES[e.type] || (e.type === 'vbeat' ? MYNAMES.pvc : e.type)}</b>${e.note ? ' - ' + esc(e.note) : ''}</span><button data-del="${i}" class="danger">Delete</button></div>`).join('')}
    <div class="dim">Add a note after a comma: "vt, after the pause". ${d > 0 ? '' : 'To cover a stretch, select it first (A and drag, or Shift+drag). '}${MY.last ? 'Enter on an empty box repeats "' + MYNAMES[MY.last] + '". ' : ''}Esc closes.</div>`;
  q.hidden = false;
  const box = $('qxText'), says = () => {
    const m = readTyped(box.value);
    $('qxSays').innerHTML = !m ? '&nbsp;' : `Enter saves it as <b>${m[0] === 'other' ? 'Other' : MYNAMES[m[0]]}</b>${m[1] ? ' with the note "' + esc(m[1]) + '"' : ''}`;
    for (const b of q.querySelectorAll('button[data-k]')) b.classList.toggle('hit', !!m && b.dataset.k === m[0]);
  };
  says(); box.oninput = says;
  box.onkeydown = e => {
    e.stopPropagation();
    if (e.key === 'Escape') closeQuick();
    else if (e.key === 'Enter') { const m = readTyped(box.value); if (m) addMine(m[0], m[1]); else if (MY.last) addMine(MY.last, ''); }
  };
  $('qxClose').onclick = closeQuick;
  for (const b of q.querySelectorAll('button[data-k]')) b.onclick = () => { const m = readTyped(box.value); addMine(b.dataset.k, m ? (m[0] === b.dataset.k ? m[1] : box.value.trim()) : ''); };
  for (const b of q.querySelectorAll('button[data-del]')) b.onclick = () => delMine(here[+b.dataset.del]);
  setTimeout(() => box.focus(), 0);
}
async function addMine(type, note) {
  if (!MY.range) return;
  const [t, t1] = MY.range, rec = S.rec;
  note = note || '';
  if (type === 'other' && !note) { toast('For "Other", type what it is in the box first'); $('qxText').focus(); return; }
  try {
    await api(`/api/rec/${rec.id}/events/label`, { json: { t, t1, type, verdict: 'added', note } });
    MY.last = type === 'other' ? MY.last : type; closeQuick(); if (S.caliper) clearSel();
    await loadMine();
    if (EV.data) { EV.data = await api(`/api/rec/${rec.id}/events`); EV.types.add(type); if (!$('evPanel').hidden) renderEvents(); }
    toast(`Entered: ${type === 'other' ? note : MYNAMES[type]} at ${fmtTime(t, 100)}. Press D there again to delete it.`);
    invalidate();
  } catch (e) { fail(e); }
}
async function delMine(e) {
  try {
    await api(`/api/rec/${S.rec.id}/events/label`, { json: { t: e.t, t1: e.t1, type: e.type, verdict: null } });
    closeQuick(); await loadMine();
    if (EV.data) { EV.data = await api(`/api/rec/${S.rec.id}/events`); if (!$('evPanel').hidden) renderEvents(); }
    toast('Deleted that event'); invalidate();
  } catch (err) { fail(err); }
}

// ---------- trends over time ----------
const TMETRICS = [   // key, name, unit, needs all wave marks (slower) rather than R peaks only
  ['HR_bpm', 'Heart rate', 'bpm', false], ['SDNN_ms', 'Heart rate variability: SDNN', 'ms', false],
  ['RMSSD_ms', 'Heart rate variability: RMSSD', 'ms', false], ['PR_ms', 'PR interval', 'ms', true],
  ['QRS_ms', 'QRS duration', 'ms', true], ['QT_ms', 'QT interval', 'ms', true], ['QTc_ms', 'QTc', 'ms', true],
  // rhythm events over time (keys starting "ev:"): how many start in each stretch of time, scaled to per hour
  ['ev:vent', 'Events per hour: all ventricular kinds', 'per hour', false], ['ev:altqrs', 'Events per hour: Alternating QRS', 'per hour', false],
  ['ev:altpct', 'Time spent in Alternating QRS', '% of the time', false], ['ev:vrun', 'Events per hour: Ventricular run (VT)', 'per hour', false],
  ['ev:bigeminy', 'Events per hour: Bigeminy', 'per hour', false], ['ev:couplet', 'Events per hour: Ventricular couplet', 'per hour', false],
  ['ev:pvc', 'Events per hour: Ventricular beat (PVC)', 'per hour', false], ['ev:vbeat', 'Events per hour: Odd-shaped beat', 'per hour', false],
  ['ev:avblock', 'Events per hour: AV block', 'per hour', false], ['ev:pause', 'Events per hour: Pause / dropped beat', 'per hour', false],
  ['ev:af', 'Events per hour: Possible atrial fibrillation', 'per hour', false], ['ev:early', 'Events per hour: Early beat', 'per hour', false],
  ['ev:run', 'Events per hour: Fast run', 'per hour', false],
];
const trIsEv = () => $('trMetric').value.startsWith('ev:');
const TREND = { data: null, seq: 0, hover: -1, box: null };
function trStatus(state, text) { const el = $('trStatus'); el.className = 'status ' + state; el.querySelector('span').textContent = text; }
function trParams() {
  const full = TMETRICS.find(m => m[0] === $('trMetric').value)[3];
  const p = new URLSearchParams({ bin: $('trBin').value });
  if ($('trSrc').value) p.set('sources', $('trSrc').value);
  if (full) p.set('full', '1');
  if (NOISE.on) p.set('skip', '1');
  if (trIsEv()) p.set('ev', EV.level);
  return p;
}
function openTrend() {
  if (!S.rec) return;
  $('trName').textContent = S.rec.name;
  $('trBin').value = dur() > 6 * 3600 ? '300' : dur() > 1800 ? '60' : '10';
  $('trend').hidden = false;
  loadTrend();
}
async function loadTrend() {
  const rec = S.rec, seq = ++TREND.seq, m = TMETRICS.find(x => x[0] === $('trMetric').value);
  trStatus('busy', trIsEv() ? 'Counting events ... the first time on a recording, finding them can take a couple of minutes.' : m[3] && dur() > 3600 ? 'Calculating ... intervals over a long recording can take half a minute the first time.' : 'Calculating ...');
  try {
    const d = await api(`/api/rec/${rec.id}/trend?${trParams()}`);
    if (seq !== TREND.seq) return;
    TREND.data = d; TREND.hover = -1;
    if (trIsEv()) {
      const total = d[m[0]].reduce((a, v) => a + v, 0), lvl = { strict: 'Strict', balanced: 'Balanced', all: 'Everything' }[d.ev_level] || d.ev_level;
      trStatus('ok', m[0] === 'ev:altpct' ? `Up to date. Calculated at ${new Date().toLocaleTimeString()}.`
        : `Up to date. ${Math.round(total * d.bin / 3600).toLocaleString()} events of this kind in the recording. Calculated at ${new Date().toLocaleTimeString()}.`);
      $('trNote').textContent = `Counts what the Arrhythmias list shows at its "${lvl}" setting: events you removed are left out, events you confirmed or entered yourself are always counted. `
        + (m[0] === 'ev:altpct' ? 'Each point is the share of that stretch of time spent in Alternating QRS.' : 'Each point is the number of events that start in that stretch of time, scaled to events per hour. A stretch-type event (a run, alternating QRS) counts once, where it starts.')
        + (d.bin < 300 ? ' With short stretches of time the per-hour figure jumps in big steps: try 5 minutes or longer.' : '');
      drawTrend(); return;
    }
    const have = d[m[0]].filter(v => v !== null).length;
    trStatus(have ? 'ok' : 'err', have
      ? `Up to date. Calculated at ${new Date().toLocaleTimeString()} from ${d.beats.toLocaleString()} beats; ${d.excluded_pct}% of beat-to-beat intervals left out as irregular.`
      : 'These marks do not give any values for this measurement. Try another set of marks, or run Auto-mark first.');
    $('trNote').textContent = m[3]
      ? 'Each point is the median of the beats in that stretch of time (at least 5 beats).'
      : 'Heart rate and variability use normal beat-to-beat intervals only: an interval is left out if it is outside 40 to 500 ms or more than 25% away from the median of the 11 beats around it (missed beats, double counts, ectopic beats). SDNN is the standard deviation of those intervals in each stretch; RMSSD is the root mean square of the differences between neighbouring intervals.';
    drawTrend();
  } catch (e) { if (seq === TREND.seq) trStatus('err', e.message); }
}
// ---- average beat: every regular beat of a stretch laid over each other ----
const AVG = { range: 'view', data: null, ref: null, seq: 0 };
function openAvg() {
  if (!S.rec) return;
  $('avgName').textContent = S.rec.name; $('avg').hidden = false;
  loadAvg();
}
async function loadAvg() {
  const rec = S.rec, seq = ++AVG.seq, el = $('avgStatus');
  const st = (c, t) => { el.className = 'status ' + c; el.querySelector('span').textContent = t; };
  let t0 = S.view.t0, t1 = S.view.t1;
  if (AVG.range === 'hour') { const c = (t0 + t1) / 2; t0 = Math.max(0, c - 1800); t1 = Math.min(dur(), c + 1800); }
  const all = AVG.range === 'all';
  for (const b of $('avgSeg').children) b.classList.toggle('on', b.dataset.r === AVG.range);
  st('busy', all || AVG.range === 'hour' ? 'Averaging ... a long stretch can take up to half a minute the first time.' : 'Averaging ...');
  try {
    const d = await api(`/api/rec/${rec.id}/avgbeat?${all ? '' : `t0=${t0}&t1=${t1}&`}${srcParam()}${skipQ()}`);
    if (seq !== AVG.seq) return;
    d.label = `${rec.name}, ${all ? 'whole recording' : fmtTime(t0, 100) + ' to ' + fmtTime(t1, 100)}`;
    AVG.data = d;
    st(d.mean ? 'ok' : 'err', d.mean
      ? `${d.n_used.toLocaleString()} beats averaged, of ${d.n_window.toLocaleString()} in ${all ? 'the whole recording' : 'this stretch'}${d.n_window > 3000 ? ' (3,000 taken evenly across it)' : ''}. Left out: beats after an irregular interval, odd-shaped beats${NOISE.on ? ', noisy stretches' : ''}.`
      : `Not enough regular beats with R marks here (${d.n_window} in this stretch). Zoom out or run Auto-mark first.`);
    drawAvg();
  } catch (e) { if (seq === AVG.seq) st('err', e.message); }
}
function drawAvg() {
  if ($('avg').hidden) return;
  const waves = $('avgPeaks').checked ? ['Pon', 'P', 'Q', 'S', 'J', 'T', 'Toff'] : ['Pon', 'Q', 'J', 'Toff'];
  const bg = getComputedStyle(document.documentElement).getPropertyValue('--bg').trim() || '#fff';
  drawAvgBeat($('avgCanvas'), AVG.data, { colors: COLOR, text: TH.trace[0], dim: TH.dim, grid: TH.grid, bg, ref: AVG.ref, showBeats: $('avgBeats').checked, waves });
  const d = AVG.data;
  $('avgTable').innerHTML = (d && d.mean ? avgBeatTable(d, AVG.ref, AVG.ref ? 'Reference' : '') : '')
    + (AVG.ref ? `<div class="dim">Reference (orange dashed line): ${esc(AVG.ref.label)}</div>` : '');
  $('avgKeep').disabled = !(d && d.mean); $('avgClear').hidden = !AVG.ref;
}
// ---- light cycle: the dark phase (lights off) is shaded on the whole-recording plots ----
const LC = { on: '07:00', off: '19:00', show: true };          // 12 h light / 12 h dark, lights on 07:00: a common facility setting
try { Object.assign(LC, JSON.parse(localStorage.getItem('lightCycle') || '{}')); } catch (e) { /* keep the defaults */ }
const lcMin = s => { const m = /^(\d\d):(\d\d)/.exec(s || ''); return m ? +m[1] * 60 + +m[2] : null; };
// stretches of the recording (seconds from its start) when the lights are off, between ta and tb
function darkSpans(ta, tb) {
  const st = S.rec && S.rec.start ? new Date(String(S.rec.start).replace(' ', 'T')) : null;
  const on = lcMin(LC.on), off = lcMin(LC.off);
  if (!LC.show || !st || isNaN(st) || on === null || off === null || on === off) return [];
  const s0 = st.getHours() * 3600 + st.getMinutes() * 60 + st.getSeconds();      // clock time at the start, in seconds of the day
  const len = ((on - off + 1440) % 1440) * 60, out = [];                         // the dark phase runs from "off" for this long
  for (let d = -2; ; d++) {
    const a = d * 86400 + off * 60 - s0, b = a + len;
    if (a > tb) break;
    if (b > ta) out.push([Math.max(a, ta), Math.min(b, tb)]);
  }
  return out;
}
function shadeDark(g, ta, tb, x0, w, y, h) {
  g.save(); g.fillStyle = TH === THEMES.dark ? 'rgba(0,0,0,0.38)' : 'rgba(30,41,82,0.13)';
  for (const [a, b] of darkSpans(ta, tb)) g.fillRect(x0 + (a - ta) / (tb - ta) * w, y, (b - a) / (tb - ta) * w, h);
  g.restore();
}
function lcText() { return LC.show && S.rec && S.rec.start ? `Shaded: dark phase, lights off ${LC.off} to ${LC.on}. Change the times under More.` : ''; }
function clockAt(t) {
  const st = S.rec && S.rec.start ? new Date(String(S.rec.start).replace(' ', 'T')) : null;
  return st && !isNaN(st) ? new Date(st.getTime() + t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';
}
function drawTrend() {
  const cv = $('trCanvas'), d = TREND.data;
  if (!d || $('trend').hidden) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2), W = cv.clientWidth, H = cv.clientHeight, g = cv.getContext('2d');
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const m = TMETRICS.find(x => x[0] === $('trMetric').value), y = d[m[0]] || [], T = dur();
  const L = 54, R = 14, top = 14, bot = 28, pw = W - L - R, ph = H - top - bot;
  let lo = Infinity, hi = -Infinity;
  for (const v of y) if (v !== null) { if (v < lo) lo = v; if (v > hi) hi = v; }
  g.clearRect(0, 0, W, H);
  if (lo > hi) return;
  const pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.05 || 1; lo -= pad; hi += pad;
  if (m[0].startsWith('ev:')) lo = 0;                       // counts start at zero
  const X = t => L + t / T * pw, Y = v => top + ph - (v - lo) / (hi - lo) * ph;
  TREND.box = { L, pw, T };
  g.font = '11px ui-monospace, Consolas, monospace'; g.textBaseline = 'middle'; g.lineWidth = 1;
  const ys = niceStep((hi - lo) / 5);
  for (let v = Math.ceil(lo / ys) * ys; v <= hi; v += ys) {
    const py = Math.round(Y(v)) + 0.5;
    g.strokeStyle = TH.grid; g.beginPath(); g.moveTo(L, py); g.lineTo(W - R, py); g.stroke();
    g.fillStyle = TH.dim; g.textAlign = 'right'; g.fillText(+v.toFixed(6), L - 6, py);
  }
  const xs = [10, 30, 60, 120, 300, 600, 1800, 3600, 7200, 10800, 21600].find(k => k >= T / Math.max(3, pw / 90)) || 43200;
  for (let t = 0; t <= T + 1e-6; t += xs) {
    const px = Math.round(X(t)) + 0.5;
    g.strokeStyle = TH.grid; g.beginPath(); g.moveTo(px, top); g.lineTo(px, top + ph); g.stroke();
    g.fillStyle = TH.dim; g.textAlign = 'center';
    g.fillText(T >= 7200 ? (t / 3600).toFixed(xs % 3600 ? 1 : 0) + ' h' : fmtTime(t, 4000), px, top + ph + 9);
    const ck = clockAt(t); if (ck && pw / (T / xs) > 70) g.fillText(ck, px, top + ph + 21);
  }
  shadeDark(g, 0, T, L, pw, top, ph); $('trDark').textContent = lcText();
  g.strokeStyle = TH.line; g.strokeRect(L + 0.5, top + 0.5, pw, ph);
  g.save(); g.translate(12, top + ph / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillStyle = TH.dim;
  g.fillText(`${m[1].replace('Heart rate variability: ', '')} (${m[2]})`, 0, 0); g.restore();
  // where the main window is looking
  const vx = Math.round(X((S.view.t0 + S.view.t1) / 2)) + 0.5;
  g.strokeStyle = TH.accent; g.globalAlpha = 0.5; g.beginPath(); g.moveTo(vx, top); g.lineTo(vx, top + ph); g.stroke(); g.globalAlpha = 1;
  g.strokeStyle = TH.trace[2]; g.fillStyle = TH.trace[2]; g.lineWidth = 1.6; g.lineJoin = 'round';
  let pen = false; g.beginPath();
  y.forEach((v, i) => { if (v === null) { pen = false; return; } const px = X(d.t[i]), py = Y(v); pen ? g.lineTo(px, py) : g.moveTo(px, py); pen = true; });
  g.stroke();
  if (y.length <= 150) y.forEach((v, i) => { if (v !== null) { g.beginPath(); g.arc(X(d.t[i]), Y(v), 2.2, 0, 6.3); g.fill(); } });
  const i = TREND.hover;
  if (i >= 0 && y[i] !== null && y[i] !== undefined) {
    const px = X(d.t[i]), py = Y(y[i]);
    g.strokeStyle = TH.cursor; g.lineWidth = 1; g.beginPath(); g.moveTo(Math.round(px) + 0.5, top); g.lineTo(Math.round(px) + 0.5, top + ph); g.stroke();
    g.fillStyle = TH.trace[2]; g.beginPath(); g.arc(px, py, 4.5, 0, 6.3); g.fill();
  }
}
function trendIndex(e) {
  const b = TREND.box, d = TREND.data;
  if (!b || !d) return -1;
  const t = (e.offsetX - b.L) / b.pw * b.T;
  return t < 0 || t > b.T ? -1 : Math.min(d.t.length - 1, Math.max(0, Math.floor(t / d.bin)));
}

// ---------- drawing ----------
function lanes() {
  // fast channels share the main area (the active one gets three shares); slow ones are thin strips below it
  const slow = S.ch.map((_, i) => isSlow(i)), show = $('showSlow').checked;
  const nSlow = show ? slow.filter(Boolean).length : 0, h = S.H - AXIS_H - nSlow * SLOW_H;
  const w = S.ch.map((_, i) => slow[i] ? 0 : i === S.active ? 3 : 1), tot = w.reduce((a, b) => a + b, 0) || 1;
  const out = [];
  let y = 0;
  S.ch.forEach((_, i) => { if (!slow[i]) { out[i] = { y, h: h * w[i] / tot }; y += out[i].h; } });
  if (nSlow) y += AXIS_H;                    // the time axis of the main area sits between it and the strips
  S.ch.forEach((_, i) => { if (slow[i]) { out[i] = { y, h: show ? SLOW_H : 0, slow: true }; y += out[i].h; } });
  return out;
}
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
}
function timeStep(sp, w) {
  const raw = sp / Math.max(2, w / (S.view.t1 >= 3600 && sp < 120 ? 150 : 110));
  if (raw <= 1) return niceStep(raw);
  return [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400].find(s => s >= raw) || 28800;
}
function drawTrace(g, c, L, color, t0, t1, W) {
  const n = c.kind === 'raw' ? c.data.length : c.data.length / 2;
  if (!n) return;
  const sp = t1 - t0, off = c.kind === 'raw' ? 0 : 0.5;
  let i0 = Math.max(0, Math.floor((t0 - c.t0) / c.dt) - 1), i1 = Math.min(n - 1, Math.ceil((t1 - c.t0) / c.dt) + 1);
  if (i1 < i0) return;
  const ys = v => L.y + L.h - (v - c.lo) / (c.hi - c.lo || 1) * L.h;
  const xs = i => (c.t0 + (i + off) * c.dt - t0) / sp * W;
  g.save(); g.beginPath(); g.rect(0, L.y, W, L.h); g.clip();
  g.strokeStyle = color; g.fillStyle = color; g.lineWidth = 1.2; g.lineJoin = 'round';
  g.beginPath();
  if (c.kind === 'raw') {
    for (let i = i0; i <= i1; i++) { const x = xs(i), y = ys(c.data[i]); i === i0 ? g.moveTo(x, y) : g.lineTo(x, y); }
    g.stroke();
    if (W / (sp / c.dt) > 7) for (let i = i0; i <= i1; i++) { g.beginPath(); g.arc(xs(i), ys(c.data[i]), 2, 0, 6.3); g.fill(); }
  } else {
    for (let i = i0; i <= i1; i++) { const x = xs(i), y = ys(c.data[2 * i + 1]); i === i0 ? g.moveTo(x, y) : g.lineTo(x, y); }
    for (let i = i1; i >= i0; i--) g.lineTo(xs(i), ys(c.data[2 * i]));
    g.closePath(); g.fill(); g.stroke();
  }
  g.restore();
}
function autoscale(c, v) {
  v = v || S.view;
  if (!c.data || ($('ylock').checked && c.scaled)) return;
  const two = c.kind !== 'raw', n = two ? c.data.length / 2 : c.data.length;
  const i0 = Math.max(0, Math.floor((v.t0 - c.t0) / c.dt)), i1 = Math.min(n - 1, Math.ceil((v.t1 - c.t0) / c.dt));
  let lo = Infinity, hi = -Infinity;
  for (let i = i0; i <= i1; i++) {
    const a = two ? c.data[2 * i] : c.data[i], b = two ? c.data[2 * i + 1] : a;
    if (a < lo) lo = a; if (b > hi) hi = b;
  }
  if (lo > hi) return;
  const pad = (hi - lo) * 0.1 || Math.abs(hi) * 0.05 || 1;
  c.lo = lo - pad; c.hi = hi + pad; c.scaled = true;
}
function draw() {
  S.dirty = false;
  const W = S.W, H = S.H, g = ctx, v = S.view, sp = span();
  g.clearRect(0, 0, W, H);
  drawOverview();
  if (!S.rec) return;
  const Ls = lanes(), ph = Math.min(H - AXIS_H, ...Ls.filter(L => L.slow && L.h).map(L => L.y - AXIS_H));   // marks, grid and cursor stay above the slow strips

  // time grid and axis
  const step = timeStep(sp, W);
  g.font = '11px ui-monospace, Consolas, monospace'; g.textBaseline = 'middle';
  for (let t = Math.ceil(v.t0 / step) * step; t <= v.t1 + 1e-9; t += step) {
    const x = Math.round(tToX(t)) + 0.5;
    g.strokeStyle = TH.grid; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, ph); g.stroke();
    g.fillStyle = TH.dim; g.textAlign = 'center'; g.fillText(fmtTime(Math.round(t / step) * step, sp), x, ph + AXIS_H / 2);
  }
  // traces
  S.ch.forEach((c, i) => {
    const L = Ls[i], meta = S.rec.channels[i];
    if (L.slow) {
      if (!L.h) return;
      const cv = chView(i), cs = cv.t1 - cv.t0;
      g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--ov') || '#f8fafc'; g.fillRect(0, L.y, W, L.h);
      shadeDark(g, cv.t0, cv.t1, 0, W, L.y, L.h);
      g.strokeStyle = TH.line; g.beginPath(); g.moveTo(0, L.y + 0.5); g.lineTo(W, L.y + 0.5); g.stroke();
      const xa = (v.t0 - cv.t0) / cs * W, xb = (v.t1 - cv.t0) / cs * W;        // where the main view sits in this strip
      g.fillStyle = TH.accentFill; g.fillRect(xa, L.y, Math.max(2, xb - xa), L.h);
      g.strokeStyle = TH.accent; g.beginPath(); g.moveTo(Math.round((xa + xb) / 2) + 0.5, L.y); g.lineTo(Math.round((xa + xb) / 2) + 0.5, L.y + L.h); g.stroke();
      let now = '';
      if (c.data) {
        const was = c.scaled; c.scaled = false; autoscale(c, cv); c.scaled = was;
        if (c.data.length > 20) {            // ignore brief dropouts when choosing the scale: 1st to 99th centile, with a margin
          const srt = Float32Array.from(c.data).filter(Number.isFinite).sort(), p1 = srt[Math.floor(srt.length * 0.01)], p99 = srt[Math.floor(srt.length * 0.99)], m = (p99 - p1) * 0.15 || 0.5;
          c.lo = p1 - m; c.hi = p99 + m;
        }
        drawTrace(g, c, { y: L.y + 15, h: L.h - 19 }, TH.trace[i % TH.trace.length], cv.t0, cv.t1, W);
        const two = c.kind !== 'raw', k = Math.round(((v.t0 + v.t1) / 2 - c.t0) / c.dt - (two ? 0.5 : 0)), n = two ? c.data.length / 2 : c.data.length;
        if (k >= 0 && k < n) now = `  now ${(two ? (c.data[2 * k] + c.data[2 * k + 1]) / 2 : c.data[k]).toFixed(1)}`;
      }
      g.font = '11px ui-monospace, Consolas, monospace'; g.textBaseline = 'middle'; g.textAlign = 'left'; g.fillStyle = TH.dim;
      g.fillText(`${meta.name}${meta.unit ? ' (' + meta.unit + ')' : ''}${now}   range ${c.lo.toFixed(1)} to ${c.hi.toFixed(1)} over the whole recording. Click to go there.`, 8, L.y + 8);
      return;
    }
    autoscale(c);
    g.strokeStyle = TH.line; g.beginPath(); g.moveTo(0, L.y + L.h + 0.5); g.lineTo(W, L.y + L.h + 0.5); g.stroke();
    if (c.data && i === S.active && $('isoLine').checked && c.kind === 'raw') {
      // isoelectric line: the level the trace rests at between beats = the median of what is on screen
      const i0 = Math.max(0, Math.floor((v.t0 - c.t0) / c.dt)), i1 = Math.min(c.data.length, Math.ceil((v.t1 - c.t0) / c.dt) + 1);
      if (i1 - i0 > 20) {
        const vals = Array.from(c.data.subarray(i0, i1)).sort((a, b) => a - b), iso = vals[vals.length >> 1];
        const y = Math.round(L.y + L.h - (iso - c.lo) / (c.hi - c.lo || 1) * L.h) + 0.5;
        g.strokeStyle = TH.iso; g.lineWidth = 1.5; g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke(); g.lineWidth = 1;
      }
    }
    if (c.data) drawTrace(g, c, L, TH.trace[i % TH.trace.length], v.t0, v.t1, W);
    g.textAlign = 'left'; g.fillStyle = i === S.active ? TH.accent : TH.dim;
    const lab = `${meta.name}${meta.unit ? ' (' + meta.unit + ')' : ''}  ${c.lo.toPrecision(3)} to ${c.hi.toPrecision(3)}`;
    g.fillText(lab, 8, L.y + 11);
    if (i === S.active && winHrText()) { g.font = 'bold ' + g.font; g.fillStyle = TH.accent; g.fillText(winHrText(), 8 + g.measureText(lab).width, L.y + 11); g.font = g.font.replace('bold ', ''); }
  });

  // marks
  const A = Ls[S.active], m = S.marks;
  let rr = null;
  if (m.list) {
    let prevR = null, sum = 0, nrr = 0;
    const hov = S.hover ? nearestMark(12) : null;
    g.font = 'bold 11px system-ui, sans-serif'; g.textAlign = 'center';
    for (const k of m.list) {
      if (k.t < v.t0 || k.t > v.t1) continue;
      const x = Math.round(tToX(k.t)) + 0.5, col = COLOR[k.label] || TH.dim;
      if (k.label === 'R' && (prevR === null || k.t - prevR > 0.015)) { if (prevR !== null) { sum += k.t - prevR; nrr++; } prevR = k.t; }  // R marks from two sources on one beat count once
      // by hand: thick line with a cap; ours: thin faint line; Ponemah: short tick at the bottom of the lane
      const man = k.source === 'manual', pnm = k.source === 'ponemah', bottom = A.y + A.h;
      g.strokeStyle = col; g.fillStyle = col;
      g.globalAlpha = man ? 1 : pnm ? 0.8 : 0.4;
      g.lineWidth = (man ? 2 : 1) + (k === hov ? 1.5 : 0);
      g.beginPath(); g.moveTo(x, pnm ? bottom - 34 : A.y + 52); g.lineTo(x, pnm ? bottom - 16 : bottom); g.stroke();
      g.lineWidth = 1; g.globalAlpha = man ? 1 : 0.85;
      if (man) { g.beginPath(); g.moveTo(x - 4, A.y + 46); g.lineTo(x + 4, A.y + 46); g.lineTo(x, A.y + 53); g.closePath(); g.fill(); }
      if (sp < 3) {
        g.font = (man ? 'bold 12px' : pnm ? '10px' : '11px') + ' system-ui, sans-serif';
        g.fillText(TAG[k.label] || k.label, x, pnm ? bottom - 8 : A.y + 20 + 11 * (ROW[k.label] || 0));
      }
      g.globalAlpha = 1;
    }
    if (nrr) rr = sum / nrr;
  } else if (m.count) {
    g.fillStyle = TH.dim; g.textAlign = 'right'; g.font = '11px system-ui, sans-serif';
    g.fillText(`${m.count.toLocaleString()} marks in this range - zoom in to see them`, W - 10, A.y + 11);
  }
  const cn = (S.ch[S.active] && S.ch[S.active].clean || '').split(';'), want = $('cleanSel').value;
  $('hudClean').textContent = !want ? '' : cn[0] === 'zoom' ? 'Showing the signal as recorded: zoom in (under about 1.5 minutes) to see it cleaned'
    : cn[0] === 'average' ? `CLEANED VIEW: ${cn[1]} beats averaged with neighbours, ${cn[2]} unusual beats left as recorded`
    : cn[0] === 'baseline' ? 'Slow drift removed' : '';
  $('hudClean').style.color = want ? TH.accent : '';
  $('hudHr').textContent = rr ? `beat at cursor: HR ${(60 / rr).toFixed(0)} bpm  RR ${(rr * 1000).toFixed(1)} ms` : '';

  // rhythm events entered by hand: always shown
  if (MY.list.length) {
    g.font = 'bold 11px system-ui, sans-serif'; g.textBaseline = 'middle';
    for (const e of MY.list) {
      if (e.t1 < v.t0 || e.t > v.t1) continue;
      const xa = tToX(e.t), xb = Math.max(xa + 3, tToX(e.t1));
      g.fillStyle = EVCOL[e.type] || EVCOL.other; g.globalAlpha = 0.12; g.fillRect(xa, A.y, xb - xa, A.h);
      g.globalAlpha = 1; g.fillRect(xa, A.y + A.h - 4, xb - xa, 4); g.fillRect(xa, A.y, 2, A.h);
      if (sp < 120) { g.textAlign = 'left'; g.fillText('+ ' + (e.type === 'other' && e.note ? e.note.slice(0, 50) : (MYNAMES[e.type] || (e.type === 'vbeat' ? MYNAMES.pvc : e.type)) + (e.note ? ': ' + e.note.slice(0, 40) : '')), Math.max(xa, 4) + 5, A.y + A.h - 60); }
    }
  }
  // rhythm events in view (while the Arrhythmias panel is open)
  if (EV.data && !$('evPanel').hidden) {
    g.font = 'bold 11px system-ui, sans-serif'; g.textBaseline = 'middle';
    for (const e of evFiltered()) {
      if (e.t1 < v.t0 || e.t > v.t1) continue;
      const xa = tToX(e.type === 'early' ? e.t - e.rr / 1000 : e.t), xb = Math.max(xa + 3, tToX(e.t1));
      g.fillStyle = EVCOL[e.type]; g.globalAlpha = 0.10; g.fillRect(xa, A.y, xb - xa, A.h);
      g.globalAlpha = 1; g.fillRect(xa, A.y + A.h - 4, xb - xa, 4);
      if (sp < 30) { g.textAlign = 'left'; g.fillText(EV.data.names[e.type], Math.max(xa, 4) + 3, A.y + A.h - 46); }
    }
  }
  // caliper
  if (S.caliper) {
    const xa = tToX(S.caliper.a), xb = tToX(S.caliper.b), d = Math.abs(S.caliper.b - S.caliper.a);
    g.fillStyle = TH.accentFill; g.fillRect(Math.min(xa, xb), 0, Math.abs(xb - xa), ph);
    g.strokeStyle = TH.accent; g.beginPath(); g.moveTo(xa, 0); g.lineTo(xa, ph); g.moveTo(xb, 0); g.lineTo(xb, ph); g.stroke();
    g.fillStyle = TH.accent; g.textAlign = 'center'; g.font = 'bold 12px ui-monospace, Consolas, monospace';
    if (d > 0 && d < 2) g.fillText(`${(d * 1000).toFixed(1)} ms  (${(60 / d).toFixed(0)} bpm)`, (xa + xb) / 2, ph - 12);
  }
  // measurements: two posts, a bar between them at the height where the drag started, the reading above the bar
  const dark = TH === THEMES.dark, rc = dark ? '#67e8f9' : '#0e7490';
  for (const r of S.rulers || []) {
    const up = rulerUp(r), txt = rulerText(r);
    g.strokeStyle = rc; g.lineWidth = 1.5; g.font = 'bold 12px ui-monospace, Consolas, monospace'; g.textBaseline = 'middle';
    const tw = g.measureText(txt).width + 10;
    let lx, ly;
    if (up) {                                            // up-and-down: a post at the starting time, between the two voltages
      const x = tToX(r.a), y0 = laneY(r.va), y1 = laneY(r.vb);
      if (x < -20 || x > S.W + 20) continue;
      g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y1); g.moveTo(x - 9, y0); g.lineTo(x + 9, y0); g.moveTo(x - 9, y1); g.lineTo(x + 9, y1); g.stroke();
      lx = x + 14 + tw / 2 > S.W ? x - 14 - tw / 2 : x + 14 + tw / 2; ly = (y0 + y1) / 2;
    } else {                                             // across: a bar at the height where the drag started, between the two times
      const xa = tToX(r.a), xb = tToX(r.b), x0 = Math.min(xa, xb), x1 = Math.max(xa, xb);
      if (x1 < 0 || x0 > S.W) continue;
      const y = Math.min(Math.max(r.y, 30), ph - 12);
      g.beginPath(); g.moveTo(x0, y - 9); g.lineTo(x0, y + 9); g.moveTo(x1, y - 9); g.lineTo(x1, y + 9); g.moveTo(x0, y); g.lineTo(x1, y); g.stroke();
      lx = Math.min(Math.max((x0 + x1) / 2, tw / 2 + 2), S.W - tw / 2 - 2); ly = y - 18;
    }
    g.lineWidth = 1; g.textAlign = 'center';
    g.fillStyle = dark ? '#0d1117' : '#ffffff'; g.globalAlpha = 0.85; g.fillRect(lx - tw / 2, ly - 9, tw, 18); g.globalAlpha = 1;
    g.fillStyle = rc; g.fillText(txt, lx, ly);
  }
  // cursor
  const cx = Math.round(tToX(S.cursorT)) + 0.5;
  g.strokeStyle = TH.cursor; g.beginPath(); g.moveTo(cx, 0); g.lineTo(cx, ph); g.stroke();
  const c = S.ch[S.active];
  let val = '';
  if (c && c.data) {
    const two = c.kind !== 'raw', i = Math.round((S.cursorT - c.t0) / c.dt - (two ? 0.5 : 0));
    const n = two ? c.data.length / 2 : c.data.length;
    if (i >= 0 && i < n) val = `  ${(two ? (c.data[2 * i] + c.data[2 * i + 1]) / 2 : c.data[i]).toFixed(3)} ${S.rec.channels[S.active].unit || ''}`;
  }
  $('hudCursor').textContent = `t ${fmtTime(S.cursorT, Math.min(sp, 1))}${val}   window ${sp < 1 ? (sp * 1000).toFixed(0) + ' ms' : sp < 120 ? sp.toFixed(1) + ' s' : fmtTime(sp, 4000)}`;

  // placement "pop" animation
  const now = performance.now();
  if (NOISE.on && S.quality && S.quality.bad.length && sp < 7200) {      // stretches left out of the numbers
    const WHY = { lost: 'signal lost', nobeats: 'no clear beats', noisy: 'noisy or disturbed beats' };
    g.font = '11px system-ui, sans-serif'; g.textAlign = 'left'; g.textBaseline = 'bottom';
    for (const [a, b, k] of S.quality.bad) {
      if (b < v.t0 || a > v.t1) continue;
      const x0 = Math.max(0, tToX(a)), x1 = Math.min(W, tToX(b));
      g.fillStyle = 'rgba(215,38,61,0.09)'; g.fillRect(x0, A.y, x1 - x0, A.h);
      if (x1 - x0 > 190) { g.fillStyle = '#d7263d'; g.fillText(WHY[k] + ': left out of the numbers', x0 + 5, A.y + A.h - 4); }
    }
  }
  if (S.flash) {                                       // the beat just auto-marked: a band that fades over a second
    const k = (now - S.flash.start) / 1000;
    if (k >= 1) S.flash = null;
    else { const x0 = tToX(S.flash.t - 0.06), x1 = tToX(S.flash.t + 0.1); g.fillStyle = TH.accent; g.globalAlpha = 0.16 * (1 - k); g.fillRect(x0, A.y, x1 - x0, A.h); g.globalAlpha = 1; invalidate(); }
  }
  S.pops = S.pops.filter(p => now - p.start < 350);
  for (const p of S.pops) {
    const k = (now - p.start) / 350;
    g.strokeStyle = p.color; g.globalAlpha = 1 - k; g.lineWidth = 2;
    g.beginPath(); g.arc(tToX(p.t), A.y + 24, 6 + 22 * k, 0, 6.3); g.stroke();
    g.globalAlpha = 1; g.lineWidth = 1;
  }
  if (S.pops.length) invalidate();
}
function drawOverview() {
  const w = ov.clientWidth, h = ov.clientHeight, g = octx;
  g.clearRect(0, 0, w, h);
  const o = S.overview, hr = S.hrStrip;
  if (!S.rec) return;
  g.font = '10px system-ui, sans-serif'; g.textBaseline = 'top'; g.textAlign = 'left';
  shadeDark(g, 0, dur(), 0, w, 0, h);
  if (NOISE.on && S.quality) { g.fillStyle = 'rgba(215,38,61,0.6)'; for (const [a, b] of S.quality.bad) g.fillRect(a / dur() * w, h - 3, Math.max(1, (b - a) / dur() * w), 3); }
  if (hr) {            // heart rate over the whole recording
    let lo = Infinity, hi = -Infinity;
    for (const v of hr.HR_bpm) if (v !== null) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const pad = (hi - lo) * 0.12 || 5, y = v => 16 + (h - 30) * (1 - (v - lo + pad) / (hi - lo + 2 * pad));
    // value axis: a few round bpm values with faint lines across, so the curve can be read
    const st = niceStep((hi - lo + 2 * pad) / 3.2) || 50;
    g.textBaseline = 'middle';
    for (let v = Math.ceil((lo - pad) / st) * st; v <= hi + pad; v += st) {
      const py = Math.round(y(v)) + 0.5;
      if (py < 16 || py > h - 12) continue;
      g.strokeStyle = TH.grid; g.beginPath(); g.moveTo(34, py); g.lineTo(w, py); g.stroke();
      g.fillStyle = TH.dim; g.textAlign = 'right'; g.fillText(v.toFixed(0), 30, py);
    }
    g.textAlign = 'left';
    // time axis: hours (or minutes on a short recording) along the bottom
    const T = dur(), ts = [60, 300, 600, 1800, 3600, 7200, 14400, 21600].find(k => T / k <= 14) || 43200;
    g.textAlign = 'center';
    for (let t = ts; t < T - ts * 0.3; t += ts) {
      const px = Math.round(t / T * w) + 0.5;
      g.strokeStyle = TH.grid; g.beginPath(); g.moveTo(px, h - 12); g.lineTo(px, h - 8); g.stroke();
      g.fillStyle = TH.dim; g.fillText(ts >= 3600 ? (t / 3600) + ' h' : (t / 60) + ' min', px, h - 6);
    }
    g.textAlign = 'left'; g.textBaseline = 'top';
    g.strokeStyle = TH.trace[2]; g.lineWidth = 1.3; g.lineJoin = 'round'; g.beginPath();
    let pen = false;
    hr.HR_bpm.forEach((v, i) => { if (v === null) { pen = false; return; } const x = hr.t[i] / dur() * w; pen ? g.lineTo(x, y(v)) : g.moveTo(x, y(v)); pen = true; });
    g.stroke(); g.lineWidth = 1;
    g.fillStyle = TH.dim; g.fillText(`Heart rate, whole recording: ${lo.toFixed(0)} to ${hi.toFixed(0)} bpm. Click to go there.${LC.show && darkSpans(0, dur()).length ? '  Shaded: lights off.' : ''}`, 6, 3);
  } else if (o) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < o.data.length; i++) { const x = o.data[i]; if (x < lo) lo = x; if (x > hi) hi = x; }
    drawTrace(g, Object.assign({ lo, hi }, o), { y: 3, h: h - 6 }, TH.ovTrace, 0, dur(), w);
    g.fillStyle = TH.dim; g.fillText('Whole recording. Click to go there. (Heart rate appears here once beats are marked.)', 6, 3);
  }
  for (const e of MY.list) { g.fillStyle = EVCOL[e.type] || EVCOL.other; g.fillRect(Math.round(e.t / dur() * w) - 1, h - 12, 3, 12); }   // entered by hand
  if (EV.data && !$('evPanel').hidden) {            // where the events are, across the whole recording
    for (const e of evFiltered()) { g.fillStyle = EVCOL[e.type]; g.fillRect(Math.round(e.t / dur() * w), h - 9, 1, 9); }
  }
  const xa = S.view.t0 / dur() * w, xb = S.view.t1 / dur() * w;
  g.fillStyle = TH.accentFill; g.fillRect(xa, 0, Math.max(2, xb - xa), h);
  g.strokeStyle = TH.accent; g.strokeRect(Math.round(xa) + 0.5, 0.5, Math.max(2, Math.round(xb - xa)), h - 1);
}
function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  for (const [cv, g] of [[plot, ctx], [ov, octx]]) {
    const w = cv.clientWidth, h = cv.clientHeight;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  S.W = plot.clientWidth || 100; S.H = plot.clientHeight || 100;
  ensureData(); invalidate();
}

// ---------- input ----------
const ptrs = new Map();
let drag = null;
plot.addEventListener('pointerdown', e => {
  const sl = lanes().find(L => L.slow && L.h && e.offsetY >= L.y && e.offsetY < L.y + L.h);
  if (sl) { centerOn(e.offsetX / S.W * dur()); return; }         // temperature / activity strip: jump to that time, like the heart-rate strip
  plot.focus(); plot.setPointerCapture(e.pointerId);
  ptrs.set(e.pointerId, e.offsetX);
  S.hover = true;
  if (ptrs.size === 2) {
    const xs = [...ptrs.values()];
    drag = { mode: 'pinch', d: Math.abs(xs[0] - xs[1]) || 1, t0: S.view.t0, t1: S.view.t1, mid: xToT((xs[0] + xs[1]) / 2) };
  } else if (S.measMode && !e.shiftKey) {
    const t = Math.min(Math.max(xToT(e.offsetX), 0), dur());
    S.rulers.push({ a: t, b: t, y: e.offsetY, y1: e.offsetY, x: e.offsetX, x1: e.offsetX, va: laneV(e.offsetY), vb: laneV(e.offsetY) }); if (S.rulers.length > 12) S.rulers.shift();
    drag = { mode: 'meas', x: e.offsetX };
  } else if (e.shiftKey || S.selMode) {
    const t = xToT(e.offsetX), old = !S.selMode && selRange();
    // Shift+click with an area already selected moves its nearer end here: scroll anywhere, then Shift+click to stretch it
    S.caliper = old && old[1] > old[0] ? { a: Math.abs(t - old[0]) < Math.abs(t - old[1]) ? old[1] : old[0], b: t } : { a: t, b: t };
    drag = { mode: 'cal', moved: true, x: e.offsetX }; $('selBar').hidden = true; autoScrollSel();
  } else drag = { mode: 'pan', x: e.offsetX, y: e.offsetY, t0: S.view.t0, moved: false };
  invalidate();
});
plot.addEventListener('pointermove', e => {
  if (ptrs.has(e.pointerId)) ptrs.set(e.pointerId, e.offsetX);
  if (drag && drag.mode === 'pinch' && ptrs.size === 2) {
    const xs = [...ptrs.values()], f = drag.d / (Math.abs(xs[0] - xs[1]) || 1);
    setView(drag.mid - (drag.mid - drag.t0) * f, drag.mid + (drag.t1 - drag.mid) * f);
    return;
  }
  if (drag && drag.mode === 'meas') { const r = S.rulers[S.rulers.length - 1]; r.b = Math.min(Math.max(xToT(e.offsetX), 0), dur()); r.x1 = e.offsetX; r.y1 = e.offsetY; r.vb = laneV(e.offsetY); S.cursorT = r.b; invalidate(); return; }
  if (drag && drag.mode === 'cal') { drag.x = e.offsetX; S.caliper.b = Math.min(Math.max(xToT(e.offsetX), 0), dur()); S.cursorT = S.caliper.b; invalidate(); return; }
  if (drag && drag.mode === 'pan') {
    const dx = e.offsetX - drag.x;
    if (Math.abs(dx) > 3) drag.moved = true;
    if (drag.moved) { const d = dx / S.W * span(); setView(drag.t0 - d, drag.t0 - d + span()); }
  }
  if (e.pointerType === 'mouse' || !drag || !drag.moved) {
    S.hover = true; S.cursorT = Math.min(Math.max(xToT(e.offsetX), 0), dur()); S.cursorY = e.offsetY; invalidate();
  }
});
function endPtr(e) {
  ptrs.delete(e.pointerId);
  if (drag && drag.mode === 'pan' && !drag.moved && S.rec) {
    // a tap on a lane's label makes that channel the active one
    const Ls = lanes(), i = Ls.findIndex(L => L.h && drag.y >= L.y && drag.y < L.y + 22);
    if (i >= 0 && drag.x < 220 && i !== S.active) { S.active = i; S.ch.forEach(c => { c.scaled = false; if ($('cleanSel').value) c.data = null; }); ensureData(); loadOverview().catch(fail); }
  }
  if (drag && drag.mode === 'meas') { const r = S.rulers[S.rulers.length - 1]; if (r && Math.abs(r.x1 - r.x) < 3 && Math.abs(r.y1 - r.y) < 3) S.rulers.pop(); }
  if (drag && drag.mode === 'cal') { if (S.selMode) setSelMode(false); if (selRange()[1] - selRange()[0] > 0) showSelBar(); else clearSel(); }
  if (!ptrs.size) drag = null;
  invalidate();
}
// while selecting, holding the pointer near (or past) either edge scrolls the trace, so an area can be longer than the window
function autoScrollSel() {
  const timer = setInterval(() => {
    if (!drag || drag.mode !== 'cal') { clearInterval(timer); return; }
    const edge = 50, x = drag.x, over = x < edge ? x - edge : x > S.W - edge ? x - (S.W - edge) : 0;
    if (!over) return;
    const d = Math.max(-1, Math.min(1, over / 120)) * span() * 0.05;
    const t0 = Math.min(Math.max(S.view.t0 + d, 0), Math.max(0, dur() - span()));
    if (t0 !== S.view.t0) { setView(t0, t0 + span()); S.caliper.b = Math.min(Math.max(xToT(Math.min(Math.max(x, 0), S.W)), 0), dur()); S.cursorT = S.caliper.b; invalidate(); }
  }, 30);
}
plot.addEventListener('pointerup', endPtr);
plot.addEventListener('pointercancel', endPtr);
plot.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse' && !drag) { S.hover = false; invalidate(); } });
plot.addEventListener('wheel', e => {
  e.preventDefault();
  if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) pan((e.deltaX || e.deltaY) / S.W);
  else zoom(Math.exp(e.deltaY * 0.0015), xToT(e.offsetX));
}, { passive: false });

let ovDrag = false;
const ovGo = e => { if (S.rec) { const t = e.offsetX / ov.clientWidth * dur(); S.cursorT = t; setView(t - span() / 2, t + span() / 2); } };
ov.addEventListener('pointerdown', e => { ov.setPointerCapture(e.pointerId); ovDrag = true; ovGo(e); });
ov.addEventListener('pointermove', e => { if (ovDrag) ovGo(e); });
ov.addEventListener('pointerup', () => { ovDrag = false; });

window.addEventListener('keydown', e => {
  if (/INPUT|TEXTAREA/.test(e.target.tagName) && e.target.type !== 'checkbox') return;
  if (!$('evQuick').hidden && !e.ctrlKey && !e.metaKey && !e.altKey) {            // choosing the kind of event
    if (e.key === 'Escape') { closeQuick(); e.preventDefault(); return; }
    if (e.key.toLowerCase() === 'd') { closeQuick(); e.preventDefault(); return; }
  }
  if (e.target.tagName === 'SELECT') { if (e.key.length !== 1 || !S.rec) return; e.target.blur(); }   // a letter typed while a drop-down still has focus is a shortcut, not a choice
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if ((e.ctrlKey || e.metaKey) && k === 'z') { e.preventDefault(); undo(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (k === 'Escape') {
    const open = ['help', 'remark', 'pnm', 'trend', 'avg', 'ai'].filter(id => !$(id).hidden);
    if (open.length) open.forEach(id => { $(id).hidden = true; });
    else if (S.measMode) setMeasMode(false);
    else if (S.caliper || S.selMode) { setSelMode(false); clearSel(); }
    else if (!$('evPanel').hidden) toggleEvents(false);
    else togglePanel(false);
    closeMenus(); return;
  }
  if (['help', 'remark', 'pnm', 'trend', 'avg'].some(id => !$(id).hidden)) return;   // a dialog is open: no marking keys
  if (k === 'h' || k === '?') { $('help').hidden = !$('help').hidden; return; }
  if (k === 'n' && AI.queue && $('ai').hidden) { nextInQueue(e.shiftKey ? -1 : 1); return; }
  if (!S.rec) return;
  const label = { p: e.shiftKey ? 'P' : 'Pon', q: 'Q', r: 'R', s: e.shiftKey ? 'S' : 'J', j: 'J', t: e.shiftKey ? 'T' : 'Toff' }[k];
  if (label) {
    e.preventDefault();
    if (!WAVES.has(label)) toast(`${LABELS.find(l => l.id === label).name} marks are hidden. Tick it under "Waves shown" to use it.`);
    else place(label);
    return;
  }
  const acts = {
    x: e.shiftKey ? deleteBeat : deleteNearest, Delete: e.shiftKey ? deleteBeat : deleteNearest, Backspace: deleteNearest,
    a: () => setSelMode(!S.selMode), k: () => setMeasMode(!S.measMode), g: openTrend, v: openAvg, c: () => autoMark('beat'), w: () => autoMark('win'), i: () => learnedMark(e.shiftKey ? 'win' : 'beat'), e: () => toggleEvents(), ']': () => stepEvent(1), '[': () => stepEvent(-1),
    n: () => jumpBeat(1), b: () => jumpBeat(-1),
    ArrowLeft: () => pan(e.shiftKey ? -0.9 : -0.2), ArrowRight: () => pan(e.shiftKey ? 0.9 : 0.2),
    ArrowUp: () => zoom(0.6), ArrowDown: () => zoom(1 / 0.6),
    ' ': () => pan(e.shiftKey ? -0.9 : 0.9),
    f: () => setView(0, dur()),
    1: () => centerOn(S.cursorT, 0.5), 2: () => centerOn(S.cursorT, 5), 3: () => centerOn(S.cursorT, 60),
    l: () => { $('ylock').checked = !$('ylock').checked; invalidate(); },
    m: () => togglePanel(), d: openQuick, j: () => { $('jumpBox').focus(); $('jumpBox').select(); },
  };
  if (acts[k]) { e.preventDefault(); acts[k](); }
});

// ---------- wiring ----------
const bar = $('labels');
for (const l of LABELS) {
  const b = document.createElement('button');
  b.innerHTML = `${l.name}<small>${l.key}</small>`;
  b.hidden = !WAVES.has(l.id);
  b.dataset.label = l.id;
  b.onclick = () => place(l.id);
  bar.appendChild(b);
}
const extra = (html, fn, cls, id) => {
  const b = document.createElement('button');
  b.className = cls || 'del'; b.innerHTML = html; b.onclick = fn; if (id) b.id = id;
  bar.appendChild(b);
};
bar.appendChild(Object.assign(document.createElement('span'), { className: 'gap' }));
extra('Delete mark<small>X</small>', deleteNearest);
extra('Delete beat<small>Shift+X</small>', deleteBeat);
extra('Select area<small>A</small>', () => setSelMode(!S.selMode), 'del', 'btnSel');
extra('Measure<small>K</small>', () => setMeasMode(!S.measMode), 'del', 'btnMeasure');
extra('Undo<small>Ctrl+Z</small>', undo);

function closeMenus() { for (const d of document.querySelectorAll('.drop')) d.hidden = true; }
for (const m of document.querySelectorAll('.menu')) {
  const b = m.querySelector('.menubtn'), d = m.querySelector('.drop');
  b.onclick = e => {
    e.stopPropagation(); const was = d.hidden; closeMenus(); d.hidden = !was;
    if (!d.hidden) {                               // keep the menu on the screen wherever its button has ended up
      d.style.left = d.style.right = d.style.maxHeight = '';
      const r = d.getBoundingClientRect();
      if (r.left < 6) { d.style.left = (6 - r.left + d.offsetLeft) + 'px'; d.style.right = 'auto'; }
      else if (r.right > innerWidth - 6) { d.style.left = (d.offsetLeft - (r.right - innerWidth + 6)) + 'px'; d.style.right = 'auto'; }
      d.style.maxHeight = Math.max(160, innerHeight - d.getBoundingClientRect().top - 10) + 'px';
    }
  };
  d.addEventListener('click', e => { if (e.target.closest('button')) closeMenus(); });
}
document.addEventListener('click', e => { if (!e.target.closest('.drop')) closeMenus(); });

for (const b of document.querySelectorAll('button[data-beats]')) b.onclick = () => zoomBeats(+b.dataset.beats);
for (const b of document.querySelectorAll('button[data-secs]')) b.onclick = () => { const k = +b.dataset.secs; k ? centerOn((S.view.t0 + S.view.t1) / 2, k) : setView(0, dur()); };
for (const [k, name] of TMETRICS) $('trMetric').appendChild(Object.assign(document.createElement('option'), { value: k, textContent: name }));
$('btnTrend').onclick = openTrend; $('btnEvents').onclick = () => toggleEvents(); $('evClose').onclick = () => toggleEvents(false); $('trClose').onclick = () => { $('trend').hidden = true; };
for (const id of ['trMetric', 'trBin', 'trSrc']) $(id).onchange = loadTrend;
$('trCsv').onclick = () => { const p = trParams(); p.delete('full'); p.set('ev', EV.level); location.href = `/api/rec/${S.rec.id}/trend.csv?${p}`; };
$('trCanvas').addEventListener('pointermove', e => {
  const i = trendIndex(e), d = TREND.data;
  if (i === TREND.hover || !d) return;
  TREND.hover = i; drawTrend();
  const m = TMETRICS.find(x => x[0] === $('trMetric').value), v = i >= 0 ? d[m[0]][i] : null;
  if (i < 0) return;
  const t0 = d.t[i] - d.bin / 2, ck = clockAt(t0);
  $('trRead').textContent = `${fmtTime(t0, 4000)} to ${fmtTime(t0 + d.bin, 4000)} into the recording${ck ? ' (clock ' + ck + ')' : ''}:  ` +
    (v === null ? 'no value (too few usable beats)' : `${m[1]} ${v.toFixed(1)} ${m[2]}`) + `,  ${d.n[i].toLocaleString()} normal beats`;
});
$('trCanvas').addEventListener('click', e => {
  const i = trendIndex(e);
  if (i < 0) return;
  $('trend').hidden = true; centerOn(TREND.data.t[i], Math.min(Math.max(span(), 2), 10));
});

$('recSel').onchange = e => openRec(S.recs.find(r => r.id === e.target.value));
$('projSel').onchange = e => setProject(e.target.value);
$('btnImport').onclick = () => $('file').click();
$('file').onchange = e => { if (e.target.files[0]) importFile(e.target.files[0]); e.target.value = ''; };
$('btnPnm').onclick = () => { try { $('pnmPath').value = $('pnmPath').value || localStorage.getItem('pnmPath') || ''; } catch (e) { /* ignore */ } $('pnm').hidden = false; $('pnmPath').focus(); };
$('btnLib').onclick = () => { LIB.view = 'board'; openLib(); };
$('libStore').onclick = () => { LIB.view = LIB.view === 'storage' ? 'board' : 'storage'; if (LIB.view === 'storage') { renderStorage(); loadStorage(); } else renderLib(); }; $('libClose').onclick = () => { $('lib').hidden = true; };
$('libAddPnm').onclick = () => { $('pnmExpt').value = LIB.expt && LIB.expt !== 'Unsorted' ? LIB.expt : ''; $('btnPnm').click(); };
$('libAddFile').onclick = () => $('btnImport').click();
$('pnmScan').onclick = pnmScan; $('pnmClose').onclick = () => { $('pnm').hidden = true; };
$('pnmPath').addEventListener('keydown', e => { if (e.key === 'Enter') pnmScan(); });
$('btnDemo').onclick = makeDemo; $('btnDemo2').onclick = makeDemo;
$('darkOn').checked = LC.show; $('lightsOn').value = LC.on; $('lightsOff').value = LC.off;
for (const id of ['darkOn', 'lightsOn', 'lightsOff']) $(id).onchange = () => {
  LC.show = $('darkOn').checked; LC.on = $('lightsOn').value || LC.on; LC.off = $('lightsOff').value || LC.off;
  try { localStorage.setItem('lightCycle', JSON.stringify(LC)); } catch (e) { /* private mode */ }
  invalidate(); drawOverview(); drawTrend();
};
$('noiseOn').checked = NOISE.on;
$('noiseOn').onchange = () => {
  NOISE.on = $('noiseOn').checked;
  try { localStorage.setItem('skipNoise', NOISE.on ? '1' : '0'); } catch (e) { /* private mode */ }
  invalidate(); drawOverview(); loadHrStrip(); S.winHr = null;
  if (!$('panel').hidden) renderPanel();
  if (!$('trend').hidden) loadTrend();
};
$('btnAvg').onclick = openAvg; $('avgClose').onclick = () => { $('avg').hidden = true; };
for (const b of $('avgSeg').children) b.onclick = () => { AVG.range = b.dataset.r; loadAvg(); };
$('avgBeats').onchange = drawAvg; $('avgPeaks').onchange = drawAvg;
$('avgKeep').onclick = () => { AVG.ref = AVG.data; toast('Kept as reference. Go to another stretch or another mouse and open Average beat again to compare.'); drawAvg(); };
$('avgClear').onclick = () => { AVG.ref = null; drawAvg(); };
$('btnReport').onclick = () => { if (S.rec) openReport(S.rec.id); };

// ---- AI: beat shapes sorted into groups, and teaching the program from hand marks ----
const AI = { view: 'shapes', shapes: null, over: null, busy: false, queue: null, timer: 0 };
const KIND_NAMES = { '': 'not named', normal: 'Normal beat', ectopic: 'Ectopic beat', artefact: 'Artefact / noise', other: 'Something else' };
const GUESS = { normal: 'the usual beat', artefact: 'mostly in noisy stretches', early: 'comes early and looks different: ectopic beat or interference', other: 'a mixed bag of rare shapes', '': '' };
async function openAI() {
  $('ai').hidden = false; AI.shapes = null; renderAI();
  if (AI.view === 'shapes') loadShapes(); else loadTeach();
}
async function loadShapes() {
  if (!S.rec) { renderAI(); return; }
  try { AI.shapes = await api(`/api/rec/${S.rec.id}/shapes`); } catch (e) { fail(e); }
  renderAI();
}
async function makeShapes() {
  AI.busy = true; renderAI();
  try { AI.shapes = await api(`/api/rec/${S.rec.id}/shapes`, { method: 'POST' }); } catch (e) { fail(e); }
  AI.busy = false; renderAI();
}
async function loadTeach() {
  clearTimeout(AI.timer);
  try { AI.over = await api('/api/ai'); } catch (e) { fail(e); return; }
  if ($('ai').hidden || AI.view !== 'teach') return;
  renderAI();
  if (AI.over.training.state === 'running') AI.timer = setTimeout(loadTeach, 1500);
}
function drawShape(cv, g, ref) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const c = cv.getContext('2d'); c.scale(dpr, dpr);
  const all = g.mean.concat(ref || []), lo = Math.min(...all) - 0.1, hi = Math.max(...all) + 0.1, n = g.mean.length;
  const X = i => 4 + (w - 8) * i / (n - 1), Y = v => h - 4 - (h - 8) * (v - lo) / (hi - lo);
  const css = getComputedStyle(document.body);
  c.strokeStyle = css.getPropertyValue('--line'); c.lineWidth = 1; c.beginPath(); c.moveTo(4, Y(0)); c.lineTo(w - 4, Y(0)); c.stroke();
  c.fillStyle = 'rgba(37,99,235,0.15)'; c.beginPath();
  g.mean.forEach((v, i) => c[i ? 'lineTo' : 'moveTo'](X(i), Y(v + g.sd[i])));
  for (let i = n - 1; i >= 0; i--) c.lineTo(X(i), Y(g.mean[i] - g.sd[i]));
  c.fill();
  if (ref) { c.strokeStyle = '#9ca3af'; c.lineWidth = 1.2; c.beginPath(); ref.forEach((v, i) => c[i ? 'lineTo' : 'moveTo'](X(i), Y(v))); c.stroke(); }
  c.strokeStyle = '#2563eb'; c.lineWidth = 1.8; c.beginPath(); g.mean.forEach((v, i) => c[i ? 'lineTo' : 'moveTo'](X(i), Y(v))); c.stroke();
}
function drawHours(cv, g) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const c = cv.getContext('2d'); c.scale(dpr, dpr);
  const m = Math.max(1, ...g.hours), bw = w / g.hours.length;
  c.fillStyle = '#94a3b8'; g.hours.forEach((v, i) => { const bh = Math.max(v ? 1 : 0, (h - 1) * v / m); c.fillRect(i * bw + 0.5, h - bh, Math.max(1, bw - 1), bh); });
}
function needBar(n, need, good) {
  const p = Math.min(100, 100 * n / good), q = 100 * need / good;
  return `<div class="need"><i style="width:${p}%" class="${n >= good ? 'full' : n >= need ? 'ok' : ''}"></i><b style="left:${q}%"></b></div>`;
}
function renderAI() {
  for (const b of $('aiSeg').children) b.classList.toggle('on', b.dataset.v === AI.view);
  const body = $('aiBody');
  if (AI.view === 'shapes') {
    const d = AI.shapes;
    if (!S.rec) { body.innerHTML = '<p class="dim">Open a recording first.</p>'; return; }
    let h = `<p class="dim">Every beat of <b>${esc(S.rec.mouse || S.rec.name)}</b> sorted by the shape of its QRS, without being told anything. Beats that look like the beats around them are the usual group; the unusual ones are grouped by what they look like. Look at a few examples of each group and give it a name: named groups are how the program learns what an ectopic beat or an artefact looks like in your mice.</p>`;
    if (AI.busy) h += '<div class="status busy"><i></i><span>Sorting every beat by shape (about 10 seconds for a 24-hour recording) ...</span></div>';
    else if (!d) h += '<p class="dim">Loading ...</p>';
    else if (!d.groups) h += '<div class="row"><button id="shMake" class="accent">Sort the beats by shape</button></div>';
    else {
      h += `<div class="row" style="align-items:center"><span class="dim" style="flex:1">${d.beats.toLocaleString()} beats, ${d.groups.length} groups, sorted ${new Date(d.computed * 1000).toLocaleString()}${d.stale ? '. <b class="gone">Beats have been added or removed since: sort again.</b>' : ''}</span><button id="shMake">Sort again</button></div><div class="shgrid">`;
      for (const g of d.groups) h += `<div class="shcard${g.name ? ' named' : ''}" data-g="${g.id}">
        <canvas class="shwave"></canvas>
        <div class="shn"><b>${g.n.toLocaleString()}</b> beats <span class="dim">${(100 * g.share).toFixed(g.share < 0.01 ? 2 : 1)}%</span></div>
        <div class="shfacts">${g.id ? `likeness to usual ${g.like.toFixed(2)}<br>` : ''}${g.early < 0.95 ? `comes early (${Math.round(100 * g.early)}% of the usual interval)<br>` : ''}${Math.abs(g.size - 1) > 0.1 ? `height ${Math.round(100 * g.size)}% of usual<br>` : ''}${g.noisy > 0.1 ? `${Math.round(100 * g.noisy)}% in noisy stretches<br>` : ''}${GUESS[g.guess] ? `<i>${GUESS[g.guess]}</i>` : ''}</div>
        <canvas class="shhours" title="When in the recording these beats occur (one bar per hour)"></canvas>
        <div class="row"><select data-name="${g.id}">${Object.keys(KIND_NAMES).map(k => `<option value="${k}"${g.name === k ? ' selected' : ''}>${KIND_NAMES[k]}</option>`).join('')}</select><button data-ex="${g.id}" title="Step through examples of this group in the trace">Examples</button></div></div>`;
      h += '</div><p class="dim">Blue line: average shape of the group, 30 ms before the R peak to 60 ms after, each beat scaled to its own height; the band shows how much the beats in it differ; gray is the usual beat for comparison. "Examples" closes this window and steps through beats of that group (N for the next one).</p>';
    }
    body.innerHTML = h;
    if ($('shMake')) $('shMake').onclick = makeShapes;
    if (d && d.groups) {
      for (const card of body.querySelectorAll('.shcard')) {
        const g = d.groups.find(x => x.id === +card.dataset.g);
        drawShape(card.querySelector('.shwave'), g, g.id ? d.groups[0].mean : null); drawHours(card.querySelector('.shhours'), g);
      }
      for (const s of body.querySelectorAll('select[data-name]')) s.onchange = async () => {
        try { await api(`/api/rec/${S.rec.id}/shapes/name`, { json: { group: +s.dataset.name, name: s.value } }); d.groups.find(x => x.id === +s.dataset.name).name = s.value; s.closest('.shcard').classList.toggle('named', !!s.value); } catch (e) { fail(e); } };
      for (const b of body.querySelectorAll('button[data-ex]')) b.onclick = () => { const g = d.groups.find(x => x.id === +b.dataset.ex); startQueue(g.examples.map(t => ({ t })), `Group of ${g.n.toLocaleString()} beats${g.name ? ' (' + KIND_NAMES[g.name] + ')' : ''}`); };
    }
    return;
  }
  const o = AI.over;
  if (!o) { body.innerHTML = '<p class="dim">Counting your marks ...</p>'; return; }
  const tr = o.training;
  let h = `<p class="dim">The program can learn from what you mark by hand, from all your recordings together. Nothing leaves this computer. A learned model is tested on marks it was not shown, compared with the built-in rules on the same beats, and only offered for use when it does at least as well.</p>
    <div class="row" style="align-items:center"><button id="aiTrain" class="accent" ${tr.state === 'running' ? 'disabled' : ''}>Learn from my marks now</button>
    <span class="dim">${tr.state === 'running' ? esc(tr.label) + ' ...' : tr.state === 'error' ? '<span class="gone">' + esc(tr.label) + '</span>' : tr.state === 'done' ? 'Finished ' + new Date(tr.finished * 1000).toLocaleTimeString() : 'Takes about a minute.'}</span></div>
    <h3>1. Where the waves are <span class="dim">learned from marks you place by hand</span></h3>
    <table class="sttab aitab"><tr><th>Wave</th><th>Marked by hand</th><th>Enough?</th><th>Learned model, tested</th><th>Built-in rules, same test</th><th></th></tr>`;
  for (const w of o.waves) {
    const m = w.model && w.model.n === w.n ? w.model : null, nd = w.need;
    const left = w.n < nd.try ? `${nd.try - w.n} more to try a first model` : w.n < nd.use ? `${nd.use - w.n} more before it can be used` : w.n < nd.good ? `usable; ${nd.good - w.n} more to be dependable` : 'plenty';
    let res = '<span class="dim">not learned yet</span>', rules = '';
    if (w.model && w.model.n !== w.n && w.model.model) res = '<span class="dim">marks changed since it last learned</span>';
    else if (m && m.model) {
      const verdict = { ready: 'passed: as good as the rules or better. Key I uses it', gaps: 'passed for filling gaps: key I adds it on beats the rules leave unmarked, and leaves the rules\' marks alone', weak: w.n < nd.use ? 'not offered yet: too few marks' : 'not offered: not yet close enough to your marks' }[m.state];
      res = `on a mouse it has not seen: <b>${m.model.median} ms</b> off (middle), ${Math.round(100 * m.model.within10)}% within 10 ms${m.seen ? `<small>held-back minutes of mice it learned from: ${m.seen.median} ms, ${Math.round(100 * m.seen.within10)}% within 10 ms</small>` : ''}${m.gaps && m.gaps.n ? `<small>on the ${m.gaps.n} beats the rules left unmarked: ${m.gaps.median} ms, ${Math.round(100 * m.gaps.within10)}% within 10 ms</small>` : ''}${m.fixed ? `<small>for comparison, always using the same distance from R: ${m.fixed.median} ms</small>` : ''}<small class="${m.state === 'weak' ? 'gone' : 'okc'}">${verdict}</small>`;
      rules = m.same_beats.rules.n ? `on the ${m.same_beats.rules.n} of these beats the rules marked: rules ${m.same_beats.rules.median} ms, learned model ${m.same_beats.model.median} ms<small>the rules put no mark at all on ${m.rules.missed} of ${m.n}</small>` : `the rules marked none of these ${m.n} beats`;
    }
    h += `<tr><td><b>${w.name}</b></td><td>${w.n}<small>${w.per.length ? 'in ' + w.per.length + ' recording' + (w.per.length === 1 ? '' : 's') : ''}</small></td><td>${needBar(w.n, nd.use, nd.good)}<small>${left}</small></td><td class="from">${res}</td><td class="from">${rules}</td>
      <td>${S.rec ? `<button data-sug="${w.label}" title="Takes you to beats in the open recording that are worth marking: spread over slow and fast heart rates and over the day">Take me to beats to mark</button>` : ''}${m && m.state !== 'weak' && m.state !== 'few' && S.rec ? `<button data-use="${w.label}" title="Replace the automatic ${w.name} marks on screen with the learned model's. Your hand marks are kept.">Use on screen</button>` : ''}</td></tr>`;
  }
  const e = o.events, em = e.model, low = Math.min(e.real, e.reject);
  h += `</table>
    <p class="dim"><b>How many marks.</b> About ${o.waves[0].need.try} hand marks of a wave are needed before a model is even tried, ${o.waves[0].need.use} before it can be offered, and around ${o.waves[0].need.good} before it should be dependable. What matters as much as the number: spread them over <b>several mice</b> (at least 4 or 5, ideally from every group), over <b>slow and fast heart rates</b>, and over light and dark hours. 20 marks in each of 5 mice teach far more than 100 marks in one minute of one mouse. "Take me to beats to mark" picks such beats for you: place the mark (for T end press the T-end key at the right spot), then press N for the next beat.</p>
    <h3>2. Which arrhythmia events are real <span class="dim">learned from your Real / Not real verdicts in the arrhythmia list</span></h3>
    <table class="sttab aitab"><tr><th>Verdicts so far</th><th>Enough?</th><th>Learned checker</th></tr>
    <tr><td>${e.real} real, ${e.reject} not real${e.added ? `, ${e.added} added by you` : ''}<small>${e.per.map(p => esc(p.mouse) + ': ' + p.real + ' / ' + p.reject).join(' &middot; ')}</small></td>
    <td>${needBar(low, e.need.each, e.need.good)}<small>${low < e.need.each ? `needs at least ${e.need.each} of each kind: ${Math.max(0, e.need.each - e.real)} more real, ${Math.max(0, e.need.each - e.reject)} more not real` : low < e.need.good ? `usable; ${e.need.good} of each kind to be dependable` : 'plenty'}</small></td>
    <td class="from">${em && em.state === 'ready' ? `agrees with you on ${Math.round(100 * em.agree)}% of events it was not shown<small>finds ${Math.round(100 * em.real_found)}% of the real ones, ${Math.round(100 * em.reject_found)}% of the false ones</small>` : '<span class="dim">cannot learn yet: it has to see both kinds</span>'}</td></tr></table>
    <p class="dim">A checker can only learn the difference if it sees both real and false events. Confirming real events matters as much as removing false ones. Once it can learn, this table shows how often it agrees with you on events it was not shown.</p>
    <h3>3. Beat shapes <span class="dim">groups you named under "Beat shapes"</span></h3>
    <p class="dim">${o.shapes.filter(s => s.groups).length} of ${o.shapes.length} recordings sorted; ${o.shapes.reduce((a, s) => a + s.named, 0)} groups named. ${o.shapes.filter(s => s.named).map(s => esc(s.mouse) + ': ' + s.named).join(' &middot; ')}</p>`;
  body.innerHTML = h;
  $('aiTrain').onclick = async () => { try { await api('/api/ai/train', { method: 'POST' }); loadTeach(); } catch (err) { fail(err); } };
  for (const b of body.querySelectorAll('button[data-sug]')) b.onclick = async () => {
    try { const r = await api(`/api/rec/${S.rec.id}/suggest?label=${b.dataset.sug}`); if (!r.beats.length) { toast('No suitable beats found: analyse this recording first'); return; }
      startQueue(r.beats, `Beats to mark: ${o.waves.find(w => w.label === b.dataset.sug).name}`); } catch (err) { fail(err); } };
  for (const b of body.querySelectorAll('button[data-use]')) b.onclick = async () => {
    try { const r = await api(`/api/rec/${S.rec.id}/learned`, { json: { label: b.dataset.use, t0: S.view.t0, t1: S.view.t1 } }); $('ai').hidden = true; await loadMarks(true); toast(`Placed ${r.marked[b.dataset.use] || 0} marks from the learned model`); } catch (err) { fail(err); } };
}
// a list of beats to step through in the trace (examples of a group, or beats worth marking)
function startQueue(items, title) {
  AI.queue = { items, i: -1, title }; $('ai').hidden = true; nextInQueue(1);
}
function nextInQueue(dir) {
  const q = AI.queue; if (!q) return false;
  q.i = Math.max(0, Math.min(q.items.length - 1, q.i + dir));
  const it = q.items[q.i]; S.cursorT = it.t; centerOn(it.t, 1.2);
  const bar = $('queueBar'); bar.hidden = false;
  bar.querySelector('span').textContent = `${q.title}: ${q.i + 1} of ${q.items.length}${it.hr ? ' (' + it.hr + ' bpm)' : ''}`;
  return true;
}
$('btnAddEv').onclick = openQuick;
$('btnAI').onclick = openAI; $('aiClose').onclick = () => { $('ai').hidden = true; };
for (const b of $('aiSeg').children) b.onclick = () => { AI.view = b.dataset.v; renderAI(); if (AI.view === 'shapes') loadShapes(); else loadTeach(); };
$('qNext').onclick = () => nextInQueue(1); $('qPrev').onclick = () => nextInQueue(-1);
$('qBack').onclick = () => { $('queueBar').hidden = true; AI.queue = null; openAI(); };
$('qEnd').onclick = () => { $('queueBar').hidden = true; AI.queue = null; };
$('btnLearnBeat').onclick = () => learnedMark('beat'); $('btnLearnWin').onclick = () => learnedMark('win');
$('btnAutoBeat').onclick = () => autoMark('beat'); $('btnAutoWin').onclick = () => autoMark('win');
$('btnRemark').onclick = () => { $('rmOut').textContent = ''; $('remark').hidden = false; };
$('rmClose').onclick = () => { $('remark').hidden = true; }; $('rmRun').onclick = runRemark;
$('rmAnchor').onchange = e => { $('rmPolRow').hidden = e.target.value !== 'detect'; };
for (const s of ['srcManual', 'srcAuto', 'srcPonemah']) $(s).onchange = () => loadMarks(true);
$('btnDetect').onclick = runDetect; $('btnProp').onclick = runPropagate;
$('btnMeas').onclick = () => togglePanel(); $('panelClose').onclick = () => togglePanel(false);
$('btnHelp').onclick = () => { $('help').hidden = false; }; $('helpClose').onclick = () => { $('help').hidden = true; };
$('ylock').onchange = invalidate;
$('showSlow').onchange = () => { try { localStorage.setItem('slow', $('showSlow').checked ? '1' : '0'); } catch (e) { /* private mode */ } ensureData(); invalidate(); };
try { $('showSlow').checked = localStorage.getItem('slow') !== '0'; } catch (e) { /* private mode */ }
$('isoLine').onchange = () => { try { localStorage.setItem('iso', $('isoLine').checked ? '1' : '0'); } catch (e) { /* private mode */ } invalidate(); };
try { $('isoLine').checked = localStorage.getItem('iso') !== '0'; } catch (e) { /* private mode */ }
for (const l of LABELS) {
  const lab = document.createElement('label'), cb = document.createElement('input');
  cb.type = 'checkbox'; cb.checked = WAVES.has(l.id); cb.dataset.wave = l.id;
  cb.onchange = () => {
    cb.checked ? WAVES.add(l.id) : WAVES.delete(l.id);
    try { localStorage.setItem('waves', JSON.stringify([...WAVES])); } catch (e) { /* private mode */ }
    const btn = document.querySelector(`#labels button[data-label="${l.id}"]`); if (btn) btn.hidden = !cb.checked;
    loadMarks(true); invalidate();
  };
  const sw = document.createElement('i'); sw.className = 'sw'; sw.dataset.label = l.id;
  lab.append(cb, sw, document.createTextNode(`${l.name}${l.main ? '' : ' (not used in measurements)'}`));
  $('waveList').appendChild(lab);
}
function reloadSignal() { S.ch.forEach(c => { c.data = null; c.scaled = false; }); ensureData(); invalidate(); }
$('cleanSel').onchange = () => { try { localStorage.setItem('clean', $('cleanSel').value); } catch (e) { /* private mode */ } reloadSignal(); };
try { $('cleanSel').value = localStorage.getItem('clean') || ''; } catch (e) { /* private mode */ }
window.addEventListener('dragover', e => e.preventDefault());
window.addEventListener('drop', e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) importFile(f); });
new ResizeObserver(resize).observe(plot);
window.addEventListener('resize', () => { resize(); loadOverview().catch(() => {}); drawTrend(); drawAvg(); });

$('btnTheme').onclick = () => setTheme(TH === THEMES.light ? 'dark' : 'light');
let saved = 'light';
try { saved = localStorage.getItem('theme') || 'light'; } catch (e) { /* private mode */ }
setTheme(saved);
resize();
loadRecs().then(pollJobs).catch(fail);
