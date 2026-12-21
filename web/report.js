'use strict';
// One-page report of a recording. Everything comes from /api/rec/<id>/report; this file only lays it out.
const P = new URLSearchParams(location.search), $ = id => document.getElementById(id);
const esc = t => String(t === null || t === undefined ? '' : t).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const hm = s => { if (s < 90) return `${Math.round(s)} s`; const h = Math.floor(s / 3600), m = Math.round((s - h * 3600) / 60); return h ? `${h} h ${m} min` : `${m} min`; };
const METRICS = [['HR_bpm', 'Heart rate', 'bpm'], ['RR_ms', 'RR interval', 'ms'], ['PR_ms', 'PR', 'ms'], ['QRS_ms', 'QRS', 'ms'], ['QT_ms', 'QT', 'ms'], ['QTc_ms', 'QTc', 'ms']];
let D = null;

function clockSec(start) { const m = /(\d\d):(\d\d):(\d\d)/.exec(start || ''); return m ? +m[1] * 3600 + +m[2] * 60 + +m[3] : null; }
function darkSpans(d) {
  const s0 = clockSec(d.recording.start), mm = s => { const m = /^(\d\d):(\d\d)/.exec(s || ''); return m ? +m[1] * 60 + +m[2] : null; };
  const on = mm(d.lights.on), off = mm(d.lights.off), dur = d.recording.duration, out = [];
  if (s0 === null || on === null || off === null || on === off) return out;
  const len = ((on - off + 1440) % 1440) * 60;
  for (let k = -2; ; k++) { const a = k * 86400 + off * 60 - s0, b = a + len; if (a > dur) break; if (b > 0) out.push([Math.max(a, 0), Math.min(b, dur)]); }
  return out;
}
// one strip: a line of values over the whole recording, with the dark phase shaded
function strip(cv, d, t, v, name, unit, color, opts) {
  opts = opts || {};
  const r = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = Math.round(w * r); cv.height = Math.round(h * r);
  const g = cv.getContext('2d'); g.setTransform(r, 0, 0, r, 0, 0);
  const L = 52, R = 8, T = 5, B = opts.axis ? 18 : 4, pw = w - L - R, ph = h - T - B, dur = d.recording.duration;
  const X = s => L + s / dur * pw;
  g.fillStyle = 'rgba(30,41,82,0.11)'; for (const [a, b] of darkSpans(d)) g.fillRect(X(a), T, X(b) - X(a), ph);
  g.fillStyle = 'rgba(215,38,61,0.5)'; if (d.skip) for (const [a, b] of d.quality.bad || []) g.fillRect(X(a), T + ph - 2, Math.max(0.7, X(b) - X(a)), 2);
  const ok = v.filter(x => x !== null);
  g.font = '10.5px system-ui, sans-serif'; g.fillStyle = '#57606a';
  if (ok.length < 2) { g.textAlign = 'left'; g.textBaseline = 'middle'; g.fillText(`${name}: no values`, L + 6, T + ph / 2); }
  else {
    const srt = ok.slice().sort((a, b) => a - b); let lo = srt[Math.floor(srt.length * 0.01)], hi = srt[Math.ceil(srt.length * 0.99) - 1];
    const pad = (hi - lo) * 0.12 || 1; lo -= pad; hi += pad;
    const Y = x => T + (1 - (Math.min(Math.max(x, lo), hi) - lo) / (hi - lo)) * ph;
    g.strokeStyle = color; g.lineWidth = 1.2; g.lineJoin = 'round'; g.beginPath(); let pen = false;
    v.forEach((x, i) => { if (x === null) { pen = false; return; } pen ? g.lineTo(X(t[i]), Y(x)) : g.moveTo(X(t[i]), Y(x)); pen = true; }); g.stroke();
    g.textAlign = 'right'; g.textBaseline = 'top'; g.fillText(hi.toFixed(hi - lo < 5 ? 1 : 0), L - 4, T); g.textBaseline = 'bottom'; g.fillText(lo.toFixed(hi - lo < 5 ? 1 : 0), L - 4, T + ph);
  }
  g.strokeStyle = '#c9d1d9'; g.lineWidth = 1; g.strokeRect(L + 0.5, T + 0.5, pw - 1, ph - 1);
  g.fillStyle = '#17202b'; g.textAlign = 'left'; g.textBaseline = 'top'; g.fillText(`${name}${unit ? ' (' + unit + ')' : ''}`, L + 5, T + 3);
  if (opts.axis) {
    const s0 = clockSec(d.recording.start); g.fillStyle = '#57606a'; g.textBaseline = 'top'; g.textAlign = 'center';
    const stepH = dur > 12 * 3600 ? 3 : dur > 4 * 3600 ? 1 : dur > 3600 ? 0.5 : 1 / 6;
    const first = s0 === null ? 0 : Math.ceil(s0 / (stepH * 3600)) * stepH * 3600 - s0;
    for (let s = first; s <= dur; s += stepH * 3600) {
      const c = s0 === null ? s : (s0 + s) % 86400, hh = Math.floor(c / 3600), mi = Math.round((c - hh * 3600) / 60);
      g.fillText(s0 === null ? (s / 3600).toFixed(1) + ' h' : `${String(hh).padStart(2, '0')}:${String(mi).padStart(2, '0')}`, X(s), T + ph + 4);
      g.strokeStyle = '#c9d1d9'; g.beginPath(); g.moveTo(X(s) + 0.5, T + ph); g.lineTo(X(s) + 0.5, T + ph + 3); g.stroke();
    }
  }
}
function render(d) {
  D = d;
  const r = d.recording, q = d.quality, w = d.work || {}, hasLD = !!d.dark;
  document.title = `Report ${r.mouse || r.name}`;
  const cols = [['whole', 'Whole recording']].concat(hasLD ? [['light', `Lights on <small>${esc(d.lights.on)} to ${esc(d.lights.off)}</small>`], ['dark', `Lights off <small>${esc(d.lights.off)} to ${esc(d.lights.on)}</small>`]] : []);
  let h = `<h1>${esc(r.mouse || r.name)}</h1>
    <div class="sub">${esc(r.expt || '')}${r.group ? ' &middot; group ' + esc(r.group) : ''}${r.session ? ' &middot; ' + esc(r.session) : ''}</div>
    <div class="facts"><span><b>Recorded</b> ${esc(r.start || 'date unknown')}</span><span><b>Length</b> ${hm(r.duration)}</span>
      <span><b>Beats</b> ${(q.beats || 0).toLocaleString()}</span><span><b>Report made</b> ${new Date(d.generated * 1000).toLocaleString()}</span></div>`;
  if (!w.waves_ours && !w.by_hand) h += '<p class="warn">The waves of this recording have not been marked by this program yet (only beats or Ponemah marks). Use Analyse in the Library first for full interval numbers.</p>';
  h += `<h2>Over the recording</h2><div class="keep"><canvas id="cHr" style="height:96px"></canvas><canvas id="cHrv" style="height:62px"></canvas>
    ${d.slow.map((s, i) => `<canvas id="cS${i}" style="height:62px"></canvas>`).join('')}<canvas id="cQt" style="height:80px"></canvas>
    <p class="note">One point per ${Math.round(d.trend.bin / 60)} minutes. ${hasLD ? 'Shaded: lights off. ' : ''}${d.skip && q.bad && q.bad.length ? 'Red ticks at the bottom: stretches left out as noisy. ' : ''}Heart rate and variability use regular beat-to-beat intervals only.</p></div>`;
  h += `<div class="two"><div class="keep"><h2>Intervals</h2><table><tr><th></th>${cols.map(c => `<th>${c[1]}</th>`).join('')}</tr>`;
  for (const [k, name, unit] of METRICS) {
    h += `<tr><td>${name} <small>${unit}</small></td>`;
    for (const [c] of cols) { const m = ((d[c] || {}).metrics || {})[k]; h += `<td>${m && m.n ? `${m.median.toFixed(1)} <small>&plusmn; ${m.sd.toFixed(1)}</small>` : '-'}</td>`; }
    h += '</tr>';
  }
  h += `<tr><td>Beats measured <small>QT</small></td>${cols.map(([c]) => `<td>${((((d[c] || {}).metrics || {}).QT_ms || {}).n || 0).toLocaleString()}</td>`).join('')}</tr>
    <tr><td>Beats</td>${cols.map(([c]) => `<td>${((d[c] || {}).beats || 0).toLocaleString()}</td>`).join('')}</tr></table>
    <p class="note">Median &plusmn; standard deviation over single beats. Beat by beat, the mark placed by hand is used if there is one (${(w.by_hand || 0).toLocaleString()} hand marks), otherwise the automatic mark, otherwise Ponemah's. PR = P start to QRS start; QRS = QRS start to QRS end; QT = QRS start to T end; QTc = QT / &radic;(RR/100) (Mitchell).</p>
    <h2>Signal quality</h2>`;
  h += !q.judged ? '<p>Not judged: no beats are marked yet.</p>'
    : `<p>${q.pct}% of the recording (${hm(q.bad_s)}) ${d.skip ? 'was left out of the numbers' : 'is flagged but was <b>not</b> left out'}: ${Object.entries(q.seconds).filter(e => e[1] > 0).map(([k, s]) => `${{ lost: 'signal lost', nobeats: 'no clear beats', noisy: 'noisy or disturbed beats' }[k]} ${hm(s)}`).join(', ') || 'nothing flagged'}. ${(q.beats_out || 0).toLocaleString()} of ${(q.beats || 0).toLocaleString()} beats fall in these stretches.</p>`;
  h += `</div><div class="keep"><h2>Average beat</h2><canvas id="cAvg" style="height:250px"></canvas><div id="avgT"></div>
    <p class="note">${d.avg && d.avg.mean ? `${d.avg.n_used.toLocaleString()} regular beats taken evenly across the recording, lined up on the R peak, unfiltered. Coloured lines: median position of each mark.${d.avg_dark && d.avg_dark.mean ? ' Orange dashed: lights-off hours.' : ''}` : ''}</p></div></div>`;
  h += '<div class="keep"><h2>Rhythm events</h2>';
  const ev = d.events, types = ev.order.filter(t => ev.rows[t] && t !== 'gap' && t !== 'other');
  if (!types.length) h += '<p>None found.</p>';
  else {
    h += '<table><tr><th></th><th>Likely, not yet reviewed</th><th>Confirmed by you</th><th>Removed by you</th><th>Added by you</th></tr>';
    for (const t of types) { const x = ev.rows[t]; h += `<tr><td>${esc(ev.names[t] || t)}</td><td>${x.likely}</td><td>${x.confirmed}</td><td>${x.removed}</td><td>${x.added}</td></tr>`; }
    h += '</table>';
  }
  h += `<p class="note">"Likely" counts events the automatic checks did not explain away (balanced sensitivity). They are candidates until someone has looked at them: ${ev.reviewed} reviewed so far.${ev.checked ? '' : ' Too many candidates were found to check each one automatically.'}</p></div>`;
  $('page').innerHTML = h;
  draw();
}
function draw() {
  const d = D; if (!d) return;
  const t = d.trend.t;
  strip($('cHr'), d, t, d.trend.HR_bpm, 'Heart rate', 'bpm', '#1f5fc4');
  strip($('cHrv'), d, t, d.trend.RMSSD_ms, 'Heart rate variability, RMSSD', 'ms', '#7b3fb5');
  d.slow.forEach((s, i) => strip($('cS' + i), d, s.v.map((_, k) => (k + 0.5) * s.bin), s.v, s.name, s.unit === 'degC' ? '°C' : s.unit, i ? '#2a7d3c' : '#b8560a'));
  strip($('cQt'), d, t, d.trend.QT_ms || t.map(() => null), 'QT', 'ms', '#0b8f3c', { axis: true });
  drawAvgBeat($('cAvg'), d.avg, { ref: d.avg_dark && d.avg_dark.mean ? d.avg_dark : null, showBeats: true });
  $('avgT').innerHTML = d.avg && d.avg.mean ? avgBeatTable(d.avg_light && d.avg_light.mean ? d.avg_light : d.avg, d.avg_dark && d.avg_dark.mean ? d.avg_dark : null, 'Lights off').replace('This stretch', d.avg_light && d.avg_light.mean ? 'Lights on' : 'Whole recording') : '';
}
async function load() {
  try {
    const r = await fetch(`/api/rec/${P.get('rec')}/report?on=${encodeURIComponent(P.get('on') || '07:00')}&off=${encodeURIComponent(P.get('off') || '19:00')}&skip=${P.get('skip') === '0' ? 0 : 1}`);
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.statusText);
    render(d);
  } catch (e) { $('page').innerHTML = `<div id="wait">Could not make the report: ${esc(e.message)}</div>`; }
}
$('print').onclick = () => window.print();
$('redo').onclick = () => { $('page').innerHTML = '<div id="wait">Putting the report together ...</div>'; load(); };
window.addEventListener('resize', draw);
window.addEventListener('beforeprint', draw);
load();
