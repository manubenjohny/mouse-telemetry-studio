'use strict';
// Draws an average beat (the answer of /api/rec/<id>/avgbeat) on a canvas. Used by the viewer and by the report.
// opts: { colors: {Pon, Q, J, Toff, ...}, text, dim, grid, bg, ref (another average to compare with), refName, showBeats, waves }
const AVG_NAMES = { Pon: 'P start', P: 'P peak', Q: 'QRS start', S: 'S peak', J: 'QRS end', T: 'T peak', Toff: 'T end' };
function drawAvgBeat(cv, d, opts) {
  const o = Object.assign({ text: '#17202b', dim: '#57606a', grid: '#e3e8ee', bg: '#ffffff', showBeats: true, waves: ['Pon', 'Q', 'J', 'Toff'],
    colors: { Pon: '#1257e0', Q: '#e06c00', J: '#8a2be2', Toff: '#0b8f3c', P: '#6b7f95', S: '#8a7a3a', T: '#5f8f70' } }, opts || {});
  const r = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = Math.round(w * r); cv.height = Math.round(h * r);
  const g = cv.getContext('2d'); g.setTransform(r, 0, 0, r, 0, 0);
  g.fillStyle = o.bg; g.fillRect(0, 0, w, h);
  g.font = '11px system-ui, sans-serif';
  if (!d || !d.mean) { g.fillStyle = o.dim; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('Not enough regular beats with R marks in this stretch.', w / 2, h / 2); return; }
  const L = 46, Rm = 10, T = 32, B = 26, pw = w - L - Rm, ph = h - T - B;
  const ref = o.ref && o.ref.mean ? o.ref : null;
  const xa = Math.min(d.x0_ms, ref ? ref.x0_ms : 0), xb = Math.max(d.x0_ms + d.dt_ms * (d.mean.length - 1), ref ? ref.x0_ms + ref.dt_ms * (ref.mean.length - 1) : 0);
  let lo = Infinity, hi = -Infinity;
  const span = a => { for (const v of a) if (v !== null) { if (v < lo) lo = v; if (v > hi) hi = v; } };
  span(d.mean); if (ref) span(ref.mean);
  const pad = (hi - lo) * 0.08 || 1; lo -= pad; hi += pad;
  const X = ms => L + (ms - xa) / (xb - xa) * pw, Y = v => T + (1 - (v - lo) / (hi - lo)) * ph;
  // grid: every 10 ms, labelled every 20
  g.textBaseline = 'top'; g.textAlign = 'center';
  for (let ms = Math.ceil(xa / 10) * 10; ms <= xb; ms += 10) {
    g.strokeStyle = o.grid; g.beginPath(); g.moveTo(Math.round(X(ms)) + 0.5, T); g.lineTo(Math.round(X(ms)) + 0.5, T + ph); g.stroke();
    if (ms % 20 === 0) { g.fillStyle = o.dim; g.fillText(ms + (ms === 0 ? ' ms (R peak)' : ''), X(ms), T + ph + 5); }
  }
  g.strokeStyle = o.dim; g.setLineDash([]); g.globalAlpha = 0.6; g.beginPath(); g.moveTo(L, Math.round(Y(0)) + 0.5); g.lineTo(L + pw, Math.round(Y(0)) + 0.5); g.stroke(); g.globalAlpha = 1;
  g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillStyle = o.dim;
  g.fillText(hi.toFixed(2), L - 5, T + 6); g.fillText('0', L - 5, Y(0)); g.fillText(lo.toFixed(2), L - 5, T + ph - 6);
  g.save(); g.translate(11, T + ph / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillText(d.unit || '', 0, 0); g.restore();
  const line = (a, x0, dt) => { g.beginPath(); let pen = false; a.forEach((v, i) => { if (v === null) { pen = false; return; } const x = X(x0 + i * dt), y = Y(v); pen ? g.lineTo(x, y) : g.moveTo(x, y); pen = true; }); g.stroke(); };
  g.save(); g.beginPath(); g.rect(L, T, pw, ph); g.clip();
  if (o.showBeats && d.beats) { g.strokeStyle = o.text; g.globalAlpha = 0.07; g.lineWidth = 1; for (const b of d.beats) line(b, d.x0_ms, d.dt_ms); g.globalAlpha = 1; }
  if (ref) { g.strokeStyle = '#c2410c'; g.lineWidth = 1.6; g.setLineDash([5, 3]); line(ref.mean, ref.x0_ms, ref.dt_ms); g.setLineDash([]); }
  g.strokeStyle = o.text; g.lineWidth = 2; g.lineJoin = 'round'; line(d.mean, d.x0_ms, d.dt_ms); g.lineWidth = 1;
  g.restore();
  // marks: the median position of each mark over the beats used; the band is the middle half of the beats
  g.textBaseline = 'top'; g.textAlign = 'center';
  let row = 0;
  for (const k of o.waves) {
    const m = d.marks && d.marks[k]; if (!m) continue;
    const x = X(m.ms), c = o.colors[k] || o.text;
    g.fillStyle = c; g.globalAlpha = 0.13; g.fillRect(X(m.q1), T, Math.max(1, X(m.q3) - X(m.q1)), ph); g.globalAlpha = 1;
    g.strokeStyle = c; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, T); g.lineTo(x, T + ph); g.stroke(); g.lineWidth = 1;
    g.fillText(AVG_NAMES[k], Math.min(Math.max(x, L + 24), L + pw - 24), 3 + (row++ % 2) * 13);
  }
}
function avgBeatTable(d, ref, refName) {
  const rows = [['Heart rate', 'hr', 'bpm'], ['PR', 'PR_ms', 'ms'], ['QRS', 'QRS_ms', 'ms'], ['QT', 'QT_ms', 'ms'], ['QTc', 'QTc_ms', 'ms']];
  const val = (a, k) => !a || !a.mean ? '-' : k === 'hr' ? a.hr.toFixed(0) : (a.intervals && a.intervals[k] !== undefined ? a.intervals[k].toFixed(1) : '-');
  let h = `<table class="avgt"><tr><th></th><th>This stretch</th>${ref ? `<th>${refName || 'Reference'}</th><th>Change</th>` : ''}</tr>`;
  for (const [name, k, unit] of rows) {
    const a = val(d, k), b = val(ref, k);
    h += `<tr><td>${name} <small>${unit}</small></td><td>${a}</td>${ref ? `<td>${b}</td><td>${a !== '-' && b !== '-' ? ((+a - +b) >= 0 ? '+' : '') + (+a - +b).toFixed(1) : '-'}</td>` : ''}</tr>`;
  }
  return h + '</table>';
}
