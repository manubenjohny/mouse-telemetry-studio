"""Rhythm analysis that looks at the shape of the signal, not only at beat-to-beat intervals.

Three searches, each built on a measurement that is robust to noise:

1. Ventricular beats and runs (the arrhythmias of CPVT and other ventricular disease)
   Every beat's QRS is compared with the normal QRS of the two minutes around it (normalised
   correlation, allowing the R mark to be a couple of samples off). A beat that does not match is
   "odd-shaped". Odd beats are then grouped by pattern:
       vbeat     one odd-shaped beat between normal ones
       couplet   two in a row
       bigeminy  normal / odd / normal / odd ... at least three times
       vrun      three or more in a row (non-sustained or sustained ventricular tachycardia)
   A run is described as monomorphic (every beat alike), polymorphic (shape keeps changing) or
   bidirectional (shape alternates beat to beat: every second beat alike, neighbours unlike), which is
   the pattern typical of CPVT.

2. AV block and sinus pause
   For each pause the P wave of the preceding normal beats is used as a template and searched for inside
   the pause (matched filter). A P wave with no QRS after it is AV block; the PR intervals before it tell
   Wenckebach (lengthening) from Mobitz II (constant). No P wave in the pause is a sinus pause / SA block.

3. Atrial fibrillation
   An irregular stretch is called possible AF only when (a) the intervals are irregular in a random way
   (turning-point ratio near 2/3; breathing-related sinus arrhythmia swings smoothly and scores lower,
   bigeminy alternates and scores higher) and (b) averaging the beats aligned on R leaves no P wave
   (in sinus rhythm the P wave is locked to the QRS and survives averaging; in AF there is none).

Everything here is screening: it points at places and says what the evidence is. A person decides.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import store

SEG_S = 120.0                 # the "normal" QRS is taken from this much signal at a time
ODD = 0.70                    # QRS correlation below this = odd-shaped
SAME, UNLIKE = 0.80, 0.50     # beat-to-beat likeness within a run
NAMES = {"vrun": "Ventricular run (VT)", "couplet": "Ventricular couplet", "bigeminy": "Bigeminy",
         "altqrs": "Alternating QRS", "pvc": "Ventricular beat (PVC)", "vbeat": "Odd-shaped beat", "avblock": "AV block", "af": "Possible atrial fibrillation"}
VTYPES = ("vrun", "couplet", "bigeminy", "pvc", "vbeat")
PVC_WIDE = 1.5                # a ventricular QRS is at least this many times as wide as the animal's normal one
FAMILY, FAMILY_MIN = 0.85, 3  # beats this alike are one shape; a shape seen this often (early and wide) is a ventricular focus


def _ncorr(W: np.ndarray, t: np.ndarray) -> np.ndarray:
    Wc = W - W.mean(axis=-1, keepdims=True)
    tc = t - t.mean()
    den = np.sqrt((Wc * Wc).sum(axis=-1) * (tc * tc).sum())
    return np.where(den > 0, (Wc @ tc) / np.where(den > 0, den, 1), 0.0)


def beat_shapes(rec: str, ch: int, R: np.ndarray) -> dict:
    """For every beat: likeness to the local normal QRS (corr), size relative to it (amp), and the noise
    between beats relative to QRS size (noise). Also the recording's typical P-wave size and position."""
    meta = store.get_meta(rec)
    fs = meta["channels"][ch]["fs"]
    x = store.raw(rec, ch, meta)
    sos = signal.butter(2, [3, min(250, fs * 0.45)], "bp", fs=fs, output="sos")
    pre, post, jit = int(0.012 * fs), int(0.020 * fs), max(1, int(0.002 * fs))
    ppre = int(0.080 * fs)
    n = R.size
    corr, amp, noise = np.ones(n), np.ones(n), np.zeros(n)
    seg_tm, seg_rng, seg_wide = [], [], []
    ri = np.round(R * fs).astype(np.int64)
    edges = np.arange(0, len(x) / fs + SEG_S, SEG_S)
    cuts = np.searchsorted(R, edges)
    offs = np.arange(-pre - jit, post + jit + 1)
    for k in range(len(edges) - 1):
        a, b = cuts[k], cuts[k + 1]
        if b - a < 8:
            continue
        s0 = max(0, int(edges[k] * fs) - int(fs))
        s1 = min(len(x), int(edges[k + 1] * fs) + int(fs))
        seg = signal.sosfiltfilt(sos, np.nan_to_num(np.asarray(x[s0:s1], dtype=np.float64)))
        idx = ri[a:b] - s0
        ok = (idx >= ppre + jit) & (idx + post + jit < seg.size)
        if ok.sum() < 8:
            continue
        ii = idx[ok]
        W = seg[ii[:, None] + offs[None, :]]
        tm = np.median(W[:, jit:-jit], axis=0)
        seg_tm.append(tm)
        seg_rng.append((a, b, s0, s1, ok))
        seg_wide.append(np.median(seg[ii[:, None] + np.arange(-ppre, post + 1)[None, :]], axis=0))
        # noise between beats, insensitive to slow waves: spread of sample-to-sample steps before each beat
        nb = seg[ii[:, None] + np.arange(-int(0.045 * fs), -int(0.015 * fs))[None, :]]
        noise[a:b][ok] = 1.4826 * np.median(np.abs(np.diff(nb, axis=1)), axis=1) / np.sqrt(2)
    if not seg_tm:
        return {"corr": corr, "amp": amp, "noise": noise, "p_amp": 0.0, "p_at": 0.0, "fs": fs}
    # the recording's usual QRS: a segment whose own "normal" does not look like it (for example a
    # segment that is mostly tachycardia) is judged against the usual one instead
    glob = np.median(np.array(seg_tm), axis=0)
    wide = np.median(np.array(seg_wide), axis=0)
    for (a, b, s0, s1, ok), tm in zip(seg_rng, seg_tm):
        if _ncorr(tm[None, :], glob)[0] < 0.8:
            tm = glob
        seg = signal.sosfiltfilt(sos, np.nan_to_num(np.asarray(x[s0:s1], dtype=np.float64)))
        ii = (ri[a:b] - s0)[ok]
        W = seg[ii[:, None] + offs[None, :]]
        m = pre + post + 1
        best = np.full(ii.size, -1.0)
        for sh in range(0, 2 * jit + 1):
            best = np.maximum(best, _ncorr(W[:, sh:sh + m], tm))
        c = corr[a:b]
        c[ok] = best
        am = amp[a:b]
        am[ok] = np.ptp(W, axis=1) / max(np.ptp(tm), 1e-12)
        nz = noise[a:b]
        nz[ok] = nz[ok] / max(np.ptp(tm), 1e-12)
    # typical P wave: the biggest bump 70 to 18 ms before R in the recording-wide average beat
    w = wide - np.median(wide[:int(0.008 * fs)])
    lo, hi = ppre - int(0.070 * fs), ppre - int(0.018 * fs)
    pk = lo + int(np.argmax(np.abs(w[lo:hi])))
    return {"corr": corr, "amp": amp, "noise": noise, "fs": fs,
            "p_amp": float(abs(w[pk])), "p_at": float((pk - ppre) / fs)}


def ventricular(R: np.ndarray, sh: dict, exp: np.ndarray) -> list[dict]:
    """Group odd-shaped beats into single beats, couplets, bigeminy and runs. exp = usual RR (s) at each interval."""
    n = R.size
    if n < 30:
        return []
    nz = sh["noise"]
    limit = max(0.05, 3.0 * float(np.median(nz[nz > 0])) if (nz > 0).any() else 0.05)
    odd = (sh["corr"] < ODD) & (sh["amp"] > 0.4) & (sh["amp"] < 3.0) & (nz < limit)
    gap = np.diff(R) > 0.5                      # beats at the edge of a signal drop-out are not judged
    odd[1:] &= ~gap
    odd[:-1] &= ~gap
    ev: list[dict] = []
    used = np.zeros(n, bool)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], odd.view(np.int8), [0]])))

    def add(typ, a, b, **kw):          # beats a..b-1
        rr = np.diff(R[max(a - 1, 0):b])
        e = {"t": float(R[a]), "t1": float(R[b - 1]), "type": typ, "beats": int(b - a),
             "rr": float(np.mean(rr) * 1000) if rr.size else 0.0, "exp": float(exp[min(max(a - 1, 0), exp.size - 1)] * 1000)}
        e.update(kw)
        ev.append(e)
        used[a:b] = True

    for a, b in zip(edges[0::2], edges[1::2]):
        if b - a >= 3:
            inner = np.diff(R[a:b])
            add("vrun", a, b, rr=float(np.mean(inner) * 1000))
        elif b - a == 2:
            add("couplet", a, b)
    # bigeminy: single odd beats two apart, at least three in a row
    single = odd & ~used
    idx = np.flatnonzero(single)
    i = 0
    while i < idx.size:
        j = i
        while j + 1 < idx.size and idx[j + 1] - idx[j] == 2:
            j += 1
        if j - i >= 2:
            a, b = idx[i], idx[j] + 1
            rr = np.diff(R[max(a - 1, 0):b])
            ev.append({"t": float(R[a]), "t1": float(R[b - 1]), "type": "bigeminy", "beats": int(j - i + 1),
                       "rr": float(np.mean(rr) * 1000), "exp": float(exp[min(max(a - 1, 0), exp.size - 1)] * 1000)})
            used[a:b] = True
        i = j + 1
    for k in np.flatnonzero(odd & ~used):
        if 0 < k < n - 1:
            ev.append({"t": float(R[k]), "t1": float(R[k]), "type": "vbeat", "beats": 1,
                       "rr": float((R[k] - R[k - 1]) * 1000), "exp": float(exp[min(k - 1, exp.size - 1)] * 1000)})
    return ev


def _qrs_windows(rec: str, ch: int, times: np.ndarray):
    """The signal from 40 ms before to 60 ms after each given R mark (3-250 Hz), one row per beat."""
    meta = store.get_meta(rec)
    fs = meta["channels"][ch]["fs"]
    x = store.raw(rec, ch, meta)
    sos = signal.butter(2, [3, min(250, fs * 0.45)], "bp", fs=fs, output="sos")
    pad, pre, post = int(0.25 * fs), int(0.040 * fs), int(0.060 * fs)
    W = np.zeros((times.size, pre + post))
    ok = np.zeros(times.size, bool)
    for j, t in enumerate(times):
        i = int(round(t * fs))
        if i - pad < 0 or i + pad > len(x):
            continue
        s = signal.sosfiltfilt(sos, np.nan_to_num(np.asarray(x[i - pad:i + pad], dtype=np.float64)))
        W[j] = s[pad - pre:pad + post]
        ok[j] = True
    return W, ok, fs


def _width_ms(W: np.ndarray, fs: float) -> np.ndarray:
    """How long the complex lasts: its area divided by its height. Insensitive to where the R mark sits on it."""
    A = np.abs(W - np.median(W[:, :max(2, int(0.010 * fs))], axis=1, keepdims=True))
    return A.sum(axis=1) / np.maximum(A.max(axis=1), 1e-12) / fs * 1000.0


def _unit(W: np.ndarray) -> np.ndarray:
    Wc = W - W.mean(axis=-1, keepdims=True)
    return Wc / np.maximum(np.linalg.norm(Wc, axis=-1, keepdims=True), 1e-12)


def pvc_evidence(rec: str, ch: int, R: np.ndarray, sh: dict, exp: np.ndarray, k: np.ndarray) -> list[dict]:
    """Which of the odd-shaped single beats (indices k into R) are premature ventricular beats?

    A ventricular beat does not travel down the fast conduction system, so its QRS is WIDE as well as
    differently shaped. That is the first requirement. The second is one of:
      - it comes early, or the beat after it comes late (the rhythm is disturbed), or
      - it has the same shape as wide early beats found at least FAMILY_MIN times in this recording
        (the same ventricular focus firing again, this time not early: late-coupled or parasystolic).
    A beat that is odd-shaped but not wide, or wide with nothing else, stays an "odd-shaped beat"."""
    k = np.asarray(k, dtype=np.int64)
    if k.size == 0:
        return []
    W, ok, fs = _qrs_windows(rec, ch, R[k])
    width = _width_ms(W, fs)
    usual = np.flatnonzero(sh["corr"] > 0.9)
    pick = usual[np.linspace(0, usual.size - 1, min(usual.size, 300)).astype(int)] if usual.size else np.zeros(0, int)
    Wn, okn, _ = _qrs_windows(rec, ch, R[pick])
    normal = float(np.median(_width_ms(Wn[okn], fs))) if okn.sum() >= 10 else 0.0
    wide = ok & (normal > 0) & (width >= PVC_WIDE * normal)
    rr = R[k] - R[np.maximum(k - 1, 0)]
    nxt = R[np.minimum(k + 1, R.size - 1)] - R[k]
    ex = exp[np.clip(k - 1, 0, exp.size - 1)]
    prem, late = rr < 0.9 * ex, nxt > 1.15 * ex
    # shapes that recur among the wide early beats: one template per ventricular focus
    U = _unit(W)
    shifts = [int(s * fs / 1000) for s in range(-8, 9, 2)]
    rolled = np.stack([np.roll(U, s, axis=1) for s in shifts])          # shift, beat, sample
    tmpl, members = [], []
    for j in np.flatnonzero(wide & prem):
        if tmpl:
            c = (rolled[:, j, :] @ np.array(tmpl).T).max(axis=0)
            b = int(np.argmax(c))
            if c[b] >= FAMILY:
                members[b] += 1
                continue
        if len(tmpl) < 40:
            tmpl.append(U[j])
            members.append(1)
    keep = [i for i, n in enumerate(members) if n >= FAMILY_MIN]
    fam = np.zeros(k.size, int)
    if keep:
        T = np.array([tmpl[i] for i in keep])
        C = np.einsum("sbn,tn->sbt", rolled, T).max(axis=0)               # beat, template
        best = C.argmax(axis=1)
        hit = C[np.arange(k.size), best] >= FAMILY
        fam[hit] = np.array([members[i] for i in keep])[best[hit]]
    out = []
    for j in range(k.size):
        out.append({"pvc": bool(wide[j] and (prem[j] or late[j] or fam[j] > 0)), "wide": bool(wide[j]),
                    "width": round(float(width[j]), 1), "width_n": round(normal, 1), "prem": bool(prem[j]),
                    "late": bool(late[j]), "family": int(fam[j])})
    return out


ALT_ALGO = 1
ALT_SAME, ALT_UNLIKE, ALT_MIN = 0.80, 0.50, 8     # every second complex alike, neighbours unlike, at least this many complexes


def _complexes(rec: str, ch: int):
    """Every sharp complex in the recording, found from the signal itself (not from the R marks, which
    miss small or upside-down complexes). Returns time (s), shape window (unit length), width (ms),
    direction of the main deflection (+1 / -1), height (mV)."""
    meta = store.get_meta(rec)
    fs = meta["channels"][ch]["fs"]
    x = store.raw(rec, ch, meta)
    hi = signal.butter(2, [30, min(250, fs * 0.45)], "bp", fs=fs, output="sos")
    lo = signal.butter(2, [3, min(150, fs * 0.45)], "bp", fs=fs, output="sos")
    pad, blk = int(fs), max(1, int(0.4 * fs))
    w0, w1, step = int(0.020 * fs), int(0.030 * fs), max(1, int(fs / 500))
    a0, a1 = int(0.040 * fs), int(0.060 * fs)
    T, U, Wd, Pol, Ht = [], [], [], [], []
    n = len(x)
    for c0 in range(0, n, int(SEG_S * fs)):
        c1 = min(n, c0 + int(SEG_S * fs))
        s0, s1 = max(0, c0 - pad), min(n, c1 + pad)
        raw = np.nan_to_num(np.asarray(x[s0:s1], dtype=np.float64))
        if raw.size < 4 * blk:
            continue
        h = np.abs(signal.sosfiltfilt(hi, raw))
        m = h[:h.size // blk * blk].reshape(-1, blk).max(axis=1)
        ref = float(np.median(m[m >= np.median(m)]))
        if not ref > 8 * float(np.median(h)):
            continue                                   # no beats standing out here: lost signal or noise
        pk, _ = signal.find_peaks(h, height=0.3 * ref, distance=max(1, int(0.045 * fs)))
        pk = pk[(pk + s0 >= c0) & (pk + s0 < c1) & (pk >= a0) & (pk + a1 < raw.size)]
        if pk.size == 0:
            continue
        s = signal.sosfiltfilt(lo, raw)
        W = s[pk[:, None] + np.arange(-a0, a1)[None, :]]
        A = np.abs(W - np.median(W[:, :max(2, int(0.010 * fs))], axis=1, keepdims=True))
        Wd.append(A.sum(axis=1) / np.maximum(A.max(axis=1), 1e-12) / fs * 1000.0)
        core = W[:, a0 - int(0.012 * fs):a0 + int(0.012 * fs) + 1]
        big = np.abs(core).argmax(axis=1)
        top = core[np.arange(pk.size), big]
        Pol.append(np.sign(top))
        Ht.append(np.abs(top))
        U.append(_unit(W[:, a0 - w0:a0 + w1:step]).astype(np.float32))
        T.append((pk + s0) / fs)
    if not T:
        return None
    return (np.concatenate(T), np.concatenate(U), np.concatenate(Wd), np.concatenate(Pol), np.concatenate(Ht), fs)


def alternating(rec: str, ch: int) -> list[dict]:
    """Stretches where the QRS changes shape on every beat: A B A B A B ...

    This is what is seen on the trace, whatever the cause: bidirectional ventricular tachycardia (the
    arrhythmia typical of CPVT), ventricular bigeminy, or a fast rhythm from above the ventricles in which
    every second beat is conducted abnormally. Each stretch carries the measurements that tell these
    apart as far as one lead allows; see the checks."""
    got = _complexes(rec, ch)
    if got is None:
        return []
    T, U, Wd, Pol, Ht, fs = got
    n = T.size
    if n < ALT_MIN + 2:
        return []
    sh = max(1, U.shape[1] // 12)                       # allow the two to sit a few ms apart
    def best(i_from, lag):
        a, b = U[:n - lag], U[lag:]
        c = np.einsum("ij,ij->i", a, b)
        for k in range(1, sh + 1):
            c = np.maximum(c, np.einsum("ij,ij->i", a[:, k:], b[:, :-k]) )
            c = np.maximum(c, np.einsum("ij,ij->i", a[:, :-k], b[:, k:]))
        return c
    c1, c2 = best(0, 1), best(0, 2)
    gap = np.diff(T)
    alt = np.zeros(n, bool)
    alt[:n - 2] = (c2 >= ALT_SAME) & (c1[:n - 2] <= ALT_UNLIKE) & (gap[:n - 2] < 0.25) & (gap[1:] < 0.25)
    # runs of alternating complexes; one or two that fail (noise, a dropped complex) do not break a stretch
    idx = np.flatnonzero(alt)
    out = []
    if idx.size == 0:
        return out
    cut = np.flatnonzero(np.diff(idx) > 3)
    usual_w = float(np.median(Wd[~alt])) if (~alt).sum() > 50 else float(np.median(Wd))
    for a, b in zip(np.concatenate([[0], cut + 1]), np.concatenate([cut, [idx.size - 1]])):
        i0, i1 = int(idx[a]), int(idx[b]) + 2              # complexes i0..i1 inclusive
        if b - a + 1 < ALT_MIN - 2 or i1 - i0 + 1 < ALT_MIN:
            continue
        k = np.arange(i0, i1 + 1)
        g = np.diff(T[k]) * 1000.0
        ev, od = k[0::2], k[1::2]
        wa, wb = float(np.median(Wd[ev])), float(np.median(Wd[od]))
        if wa > wb:                                         # A = the narrower of the two shapes
            ev, od, wa, wb = od, ev, wb, wa
        before = np.diff(T[max(0, i0 - 8):i0 + 1]) * 1000.0
        g_in, g_before = float(np.median(g)), (float(np.median(before)) if before.size >= 3 else 0.0)
        last = float(before[-1]) if before.size else 0.0
        pair = float(np.median(g[0::2])) / max(float(np.median(g[1::2])), 1e-9) if g.size >= 4 else 1.0
        e = {"t": float(T[i0]), "t1": float(T[i1]), "type": "altqrs", "beats": int(k.size),
             "rr": g_in, "exp": g_before or g_in, "secs": float(T[i1] - T[i0]),
             "share": float(alt[i0:i1 - 1].mean()), "w_a": round(wa, 1), "w_b": round(wb, 1), "w_n": round(usual_w, 1),
             "flip": bool(np.median(Pol[ev]) != np.median(Pol[od])), "pair": round(max(pair, 1 / pair), 2),
             "h_ratio": round(float(np.median(Ht[od]) / max(np.median(Ht[ev]), 1e-9)), 2)}
        wide_a, wide_b = wa >= 1.4 * usual_w, wb >= 1.4 * usual_w
        regular = e["pair"] <= 1.12
        faster = g_before > 0 and g_in <= 0.9 * g_before
        abrupt = faster and last >= 1.12 * g_in
        e.update(both_wide=bool(wide_a and wide_b), regular=bool(regular), abrupt=bool(abrupt), faster=bool(faster))
        ck = e["checks"] = []
        ck.append([True, f"The QRS changes shape on every beat for {e['beats']} beats ({e['secs']:.1f} s): every second beat alike, neighbours unlike ({100 * e['share']:.0f}% of beats fit)"])
        ck.append([e["flip"], "The main deflection points the other way on every second beat (up, down, up, down)" if e["flip"]
                   else "Both shapes point the same way; they differ in form, not in direction"])
        ck.append([bool(wide_a and wide_b),
                   f"Both shapes are wide ({wa:.0f} and {wb:.0f} ms; this animal's normal QRS is {usual_w:.0f} ms): neither is a normally conducted beat" if wide_a and wide_b
                   else f"One shape is as narrow as a normal beat ({wa:.0f} ms; normal {usual_w:.0f}) and the other is wide ({wb:.0f} ms): every second beat looks normally conducted, which fits bigeminy or a conduction change better than bidirectional VT" if wide_b
                   else f"Neither shape is wide ({wa:.0f} and {wb:.0f} ms; normal {usual_w:.0f}): more likely alternating conduction or size (alternans) than ventricular beats"])
        ck.append([bool(regular), f"Evenly spaced ({g_in:.0f} ms apart, {60000 / g_in:.0f} per minute)" if regular
                   else f"Spacing alternates short-long (ratio {e['pair']:.2f}): each odd beat is coupled to the beat before it, as in bigeminy"])
        if g_before > 0:
            ck.append([bool(abrupt), f"Starts abruptly: {g_before:.0f} ms between beats just before, {g_in:.0f} ms in it" if abrupt
                       else f"Faster than the rhythm before it ({g_before:.0f} ms to {g_in:.0f} ms) but the rate drifts in rather than jumping" if faster
                       else f"No faster than the rhythm just before it ({g_before:.0f} ms): the underlying rhythm carries on and only the QRS changes"])
        ck.append([False, "P waves cannot be judged automatically at this rate. A P wave at a fixed distance before every beat would mean the rhythm comes from above the ventricles"])
        e["pattern"] = "bidirectional" if (wide_a and wide_b and regular and e["flip"]) else "bigeminy" if (wide_b and not wide_a and not regular) else "unclear"
        e["conf"] = max(0, (95 if e["pattern"] == "bidirectional" else 80) - (0 if e["share"] >= 0.8 else 15))
        out.append(e)
    return out


def alternating_saved(rec: str, ch: int) -> list[dict]:
    """alternating(), kept in the recording's analysis folder. It depends on the signal only, so it is
    worked out once and not again every time a mark changes."""
    import json
    path = store.rec_dir(rec) / "analysis" / "alternating_qrs.json"
    try:
        got = json.loads(path.read_text())
        if got.get("algo") == ALT_ALGO and got.get("ch") == ch:
            return got["events"]
    except (OSError, ValueError, KeyError):
        pass
    ev = alternating(rec, ch)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"algo": ALT_ALGO, "ch": ch, "events": ev}))
    store.swap(tmp, path)
    return ev


def describe_run(rec: str, ch: int, e: dict, R: np.ndarray) -> None:
    """Is a ventricular run monomorphic, polymorphic or bidirectional? Compares the run's beats with each other."""
    meta = store.get_meta(rec)
    fs = meta["channels"][ch]["fs"]
    x = store.raw(rec, ch, meta)
    tt = R[(R >= e["t"] - 1e-4) & (R <= e["t1"] + 1e-4)]
    if tt.size < 3:
        return
    a = max(0, int((tt[0] - 0.2) * fs))
    seg = signal.sosfiltfilt(signal.butter(2, [3, min(250, fs * 0.45)], "bp", fs=fs, output="sos"),
                             np.nan_to_num(np.asarray(x[a:int((tt[-1] + 0.2) * fs)], dtype=np.float64)))
    pre, post = int(0.012 * fs), int(0.020 * fs)
    ii = np.round(tt * fs).astype(np.int64) - a
    ii = ii[(ii >= pre) & (ii + post < seg.size)]
    if ii.size < 3:
        return
    W = seg[ii[:, None] + np.arange(-pre, post + 1)[None, :]]
    Wc = W - W.mean(axis=1, keepdims=True)
    Wn = Wc / np.maximum(np.linalg.norm(Wc, axis=1, keepdims=True), 1e-12)
    C = Wn @ Wn.T
    next1 = float(np.median(np.diag(C, 1)))
    next2 = float(np.median(np.diag(C, 2))) if ii.size >= 4 else None
    if next2 is not None and next2 >= SAME and next1 <= UNLIKE:
        e["form"] = "bidirectional"
    elif next1 >= SAME:
        e["form"] = "monomorphic"
    else:
        e["form"] = "polymorphic"
    e["alike"] = round(next1, 2)


def _p_template(seg: np.ndarray, idx: np.ndarray, fs: float, rr: float = 0.2):
    """P wave of the given (normal) beats: averaged, located, cut out. Returns (template, offset of its centre from R, size, noise)."""
    ppre = int(0.085 * fs)
    idx = idx[(idx >= ppre) & (idx < seg.size - 2)]
    if idx.size < 4:
        return None
    W = seg[idx[:, None] + np.arange(-ppre, -int(0.012 * fs))[None, :]]
    avg = np.median(W, axis=0)
    # The search runs from half a beat (at most 70 ms) before the R mark, so the T wave of the beat
    # before is not taken for the P wave, to 22 ms before the mark, so the start of the QRS is not either.
    hi = avg.size - int(0.010 * fs)
    lo = max(int(0.008 * fs), ppre - int(min(0.070, 0.5 * rr) * fs))
    if hi - lo < int(0.012 * fs):
        return None
    avg = avg - np.median(avg[max(0, lo - int(0.006 * fs)):lo + 1])
    pk = lo + int(np.argmax(np.abs(avg[lo:hi])))
    h = int(0.008 * fs)
    if pk - h < 0 or pk + h >= avg.size or pk >= hi - 1:
        return None
    tm = avg[pk - h:pk + h + 1]
    spread = 1.4826 * np.median(np.abs(W - np.median(W, axis=0))) / np.sqrt(idx.size)
    return tm, pk - ppre, float(np.ptp(tm)), float(spread), float(spread * np.sqrt(idx.size))


def _p_matches(seg: np.ndarray, tm: np.ndarray, i0: int, i1: int, size: float, fs: float) -> list[tuple[int, float]]:
    """Places in seg[i0:i1] that look like the P template: (centre index, correlation)."""
    h = tm.size // 2
    i0, i1 = max(h, i0), min(seg.size - h - 1, i1)
    if i1 - i0 < 3:
        return []
    W = np.lib.stride_tricks.sliding_window_view(seg[i0 - h:i1 + h], tm.size)
    c = _ncorr(W, tm)
    big = np.ptp(W, axis=1) >= 0.5 * size
    pk, _ = signal.find_peaks(np.where(big, c, 0.0), height=0.75, distance=max(1, int(0.03 * fs)))
    return [(int(i0 + p), float(c[p])) for p in pk]


def av_block(rec: str, ch: int, e: dict, R: np.ndarray) -> None:
    """Look for P waves inside a pause. Sets e['p'] and may turn the event into 'avblock'."""
    meta = store.get_meta(rec)
    fs = meta["channels"][ch]["fs"]
    x = store.raw(rec, ch, meta)
    a = max(0, int((e["t"] - 2.0) * fs))
    b = min(len(x), int((e["t1"] + 0.6) * fs))
    seg = signal.sosfiltfilt(signal.butter(2, [2, 80], "bp", fs=fs, output="sos"), np.nan_to_num(np.asarray(x[a:b], dtype=np.float64)))
    exp = e["exp"] / 1000.0
    before = R[(R > e["t"] - 2.0) & (R <= e["t"] + 1e-4)]
    rr = np.diff(before)
    good = np.concatenate([[False], np.abs(rr - exp) < 0.2 * exp])
    idx = np.round(before[good] * fs).astype(np.int64) - a
    tp = _p_template(seg, idx[-10:], fs, exp)
    checks = e.setdefault("checks", [])
    if tp is None or tp[2] < 4 * tp[3] or tp[2] <= 0:
        e["p"] = "unclear"
        checks.append([False, "P waves are too small or noisy here to tell AV block from a sinus pause"])
        return
    tm, off, size, _, single = tp              # off = P centre relative to R, in samples (negative)
    r0, r1 = int(round(e["t"] * fs)) - a, int(round(e["t1"] * fs)) - a
    # the search starts after the T wave of the beat before the pause (a T wave can look like a P wave),
    # but never so late that it would skip the place the next sinus P is due
    start = int(min(0.40 * exp * fs, exp * fs + off - 0.012 * fs))
    hits = _p_matches(seg, tm, r0 + start, r1 + off - int(0.012 * fs), size, fs)
    e["pr"] = round(-off * 1000.0 / fs, 1)
    # How often does the template "find" a P wave where there cannot be one? The same search is run in
    # the stretch between T and the next P of the normal beats before the pause. If it fires there, a
    # match inside the pause means nothing (small P wave, ripple of similar size and width).
    false_hits, tried = 0, 0
    bi = np.round(before * fs).astype(np.int64) - a
    for i0, i1 in zip(bi[:-1][-12:], bi[1:][-12:]):
        w0, w1 = i0 + start, i1 + off - int(0.012 * fs)
        if w1 - w0 >= int(0.008 * fs):
            tried += 1
            false_hits += bool(_p_matches(seg, tm, w0, w1, size, fs))
    e["p_false"] = round(false_hits / tried, 2) if tried else None
    can_have = max(1, int(round(e["rr"] / e["exp"])) - 1)           # dropped beats the pause has room for
    if hits and ((tried >= 4 and false_hits / tried > 0.15) or len(hits) > can_have + 1):
        e["p"] = "unclear"
        why = (f"the same search also 'finds' P waves between normal beats ({false_hits} of {tried} tried)" if tried >= 4 and false_hits / tried > 0.15
               else f"it finds {len(hits)} P-like bumps where the pause has room for {can_have}")
        checks.append([False, f"P waves cannot be picked out reliably here: {why}. This may be AV block or a sinus pause"])
        return
    if size < 3.0 * single:
        # a P wave this small cannot be seen reliably in one beat: neither a match nor its absence proves anything
        e["p"] = "unclear"
        checks.append([False, f"This animal's P wave ({size * 1000:.0f} uV) is too close to the noise to be seen in a single beat: cannot tell AV block from a sinus pause here"])
        return
    if not hits:
        e["p"] = "none"
        checks.append([True, f"No P wave in the pause (P waves before it are clear, {size * 1000:.0f} uV): sinus pause or sinoatrial block, not AV block"])
        return
    due = r0 + int(round(exp * fs)) + off                       # where the next sinus P should fall
    ontime = abs(hits[0][0] - due) <= 0.2 * exp * fs
    e["type"], e["p"], e["np"] = "avblock", "blocked", len(hits)
    e["pcorr"] = round(max(c for _, c in hits), 2)
    checks.append([True, f"{len(hits)} P wave{'s' if len(hits) > 1 else ''} in the pause with no QRS after {'it' if len(hits) == 1 else 'them'} (match with the normal P wave {e['pcorr']:.2f})"])
    checks.append([bool(ontime), "The blocked P wave comes on time for the sinus rhythm: second-degree AV block" if ontime
                   else "The blocked P wave comes early: a premature atrial beat that was not conducted, rather than AV block proper"])
    e["ontime"] = bool(ontime)
    # PR of the beats leading up to the pause: lengthening = Wenckebach (Mobitz I), steady = Mobitz II
    prs = []
    for t in before[-4:]:
        i = int(round(t * fs)) - a
        m = _p_matches(seg, tm, i + off - int(0.02 * fs), i + off + int(0.02 * fs), size, fs)
        if m:
            prs.append((i - max(m, key=lambda z: z[1])[0]) * 1000.0 / fs)
    if len(prs) >= 3:
        grow = prs[-1] - prs[0]
        e["pr_trend"] = round(grow, 1)
        if grow >= 3.0 and prs[-1] >= max(prs) - 0.5:
            e["block"] = "Mobitz I (Wenckebach)"
            checks.append([True, f"PR lengthens over the beats before it (by {grow:.0f} ms): Wenckebach (Mobitz I) pattern"])
        else:
            e["block"] = "Mobitz II" if len(hits) == 1 else "high-grade"
            checks.append([True, f"PR steady before it (change {grow:+.0f} ms): Mobitz II pattern" if len(hits) == 1
                           else f"{len(hits)} P waves in a row not conducted: high-grade AV block"])


def afib(rec: str, ch: int, e: dict, R: np.ndarray, sh: dict) -> None:
    """Decide whether an irregular stretch looks like atrial fibrillation. May turn the event into 'af'."""
    meta = store.get_meta(rec)
    fs = meta["channels"][ch]["fs"]
    tt = R[(R >= e["t"] - 1e-4) & (R <= e["t1"] + 1e-4)]
    checks = e.setdefault("checks", [])
    if tt.size < 20:
        return
    rr = np.diff(tt)
    rr = rr[(rr > 0.04) & (rr < 0.5)]
    if rr.size < 16:
        return
    d = np.diff(rr)
    nrm = float(np.sqrt(np.mean(d * d)) / np.mean(rr))
    mid = rr[1:-1]
    tpr = float(np.mean(((mid > rr[:-2]) & (mid > rr[2:])) | ((mid < rr[:-2]) & (mid < rr[2:]))))
    e["nrmssd"], e["tpr"] = round(nrm, 3), round(tpr, 2)
    random_like = 0.48 <= tpr <= 0.85            # 2/3 for random intervals; wide because short stretches scatter
    checks.append([random_like,
                   f"Intervals vary at random from beat to beat (turning-point ratio {tpr:.2f}; random is about 0.67)" if random_like
                   else f"Intervals swing smoothly up and down (turning-point ratio {tpr:.2f}): breathing-related sinus arrhythmia, not fibrillation" if tpr < 0.48
                   else f"Intervals alternate long/short (turning-point ratio {tpr:.2f}): bigeminy or alternating block, not fibrillation"])
    # P wave after averaging the beats on R, compared with the same measurement on the steady beats of
    # the minute around this stretch (same number of beats, same filter), so the two are like for like
    x = store.raw(rec, ch, meta)
    for reach in (30.0, 180.0):                    # look further out if there are no steady beats close by
        a = max(0, int((tt[0] - reach) * fs))
        near = R[(R >= tt[0] - reach) & (R <= tt[-1] + reach)]
        nrr = np.diff(near)
        calm = np.abs(np.diff(nrr)) < 0.10 * nrr[1:]              # an interval much like the one before it
        steady = np.zeros(near.size, bool)
        steady[2:-1] = calm[:-1] & calm[1:]
        steady &= (near < tt[0] - 0.05) | (near > tt[-1] + 0.05)
        ref_t = near[steady]
        if ref_t.size >= 20:
            break
    seg = signal.sosfiltfilt(signal.butter(2, [2, 80], "bp", fs=fs, output="sos"),
                             np.nan_to_num(np.asarray(x[a:min(len(x), int((tt[-1] + reach) * fs))], dtype=np.float64)))
    tp = _p_template(seg, np.round(tt * fs).astype(np.int64) - a, fs, float(np.median(rr)))
    if ref_t.size < 20:
        checks.append([False, "Not enough steady beats nearby to compare P waves with: cannot tell fibrillation from sinus arrhythmia here"])
        return
    pick = ref_t[np.linspace(0, ref_t.size - 1, min(ref_t.size, tt.size)).astype(int)]
    ref = _p_template(seg, np.round(pick * fs).astype(np.int64) - a, fs, float(np.median(rr)))
    if ref is None or ref[2] <= 0 or ref[2] < 4 * ref[3]:
        checks.append([False, "P waves are too small or noisy around here to judge"])
        return
    e["p_weak"] = bool(ref[2] < 8 * ref[3])         # a small P wave makes "no P wave" a less certain finding
    if e["p_weak"]:
        checks.append([False, "This animal's P wave is small compared with the noise here, so 'no P wave' is less certain"])
    if tp is None:                                  # nothing that could be a P wave stands out before these beats
        ratio, like = 0.0, 0.0
    else:
        ratio = tp[2] / ref[2]
        # does what is left look like the P wave, in the same place?
        like = float(_ncorr(tp[0][None, :], ref[0])[0]) if abs(tp[1] - ref[1]) <= 0.008 * fs else 0.0
        if tp[2] < 4 * tp[3] and like < 0.3:
            ratio = 0.0                             # what is left is within the noise
    e["p_ratio"], e["p_like"] = round(float(ratio), 2), round(like, 2)
    absent = ratio < 0.4 or (like < 0.3 and ratio < 0.6)
    # Averaging on R smears a P wave whose distance from the QRS varies (a changing PR interval), which
    # would look like "no P wave". So also look for the P wave beat by beat, allowed to sit up to 20 ms
    # earlier or later than usual, and compare how often it is found with the steady beats nearby.
    def share(times, tm):
        ii = np.round(times * fs).astype(np.int64) - a
        got = [bool(_p_matches(seg, tm, i + ref[1] - int(0.02 * fs), i + ref[1] + int(0.02 * fs), ref[2], fs)) for i in ii]
        return float(np.mean(got)) if got else 0.0
    # Noise alone "matches" some of the time. The upside-down P wave is the control: noise matches it as
    # often as the real one, a true P wave does not. Only the excess over that control counts as P waves seen.
    seen_ref, seen = share(pick, ref[0]) - share(pick, -ref[0]), share(tt, ref[0]) - share(tt, -ref[0])
    e["p_seen"], e["p_seen_ref"] = round(seen, 2), round(seen_ref, 2)
    if seen_ref >= 0.4:                              # the P wave can be found in single beats here
        if seen >= 0.5 * seen_ref:
            absent = False
            checks.append([False, f"Looking beat by beat, a P wave is found before these beats about as often as in the steady beats nearby ({100 * seen:.0f}% against {100 * seen_ref:.0f}%, after allowing for chance matches), at a varying distance from the QRS: P waves are present, so not fibrillation"])
            return
        checks.append([True, f"Looking beat by beat, a P wave is found before far fewer of these beats than in the steady beats nearby ({100 * max(seen, 0):.0f}% against {100 * seen_ref:.0f}%, after allowing for chance matches)"])
    else:
        e["p_weak"] = True
        if seen_ref >= 0.1 and seen >= 0.7 * seen_ref:
            e["p_same"] = True
            checks.append([False, f"Beat by beat, a P wave shows up before these beats about as often as in the steady beats nearby ({100 * seen:.0f}% against {100 * seen_ref:.0f}%): P waves are probably still there, hidden from the average by a varying PR"])
    checks.append([bool(absent),
                   f"No consistent P wave before the beats (after averaging, {100 * ratio:.0f}% of the size of the P wave of the steady beats nearby, likeness {like:.2f})" if absent
                   else f"A normal P wave sits before the beats ({100 * ratio:.0f}% of the size seen in the steady beats nearby, likeness {like:.2f}): the atria are beating in step, so not fibrillation"])
    same_qrs = float(np.median(sh["corr"][np.searchsorted(R, tt[0]):np.searchsorted(R, tt[-1]) + 1])) >= 0.85
    checks.append([bool(same_qrs), "QRS keeps its normal shape (conducted from above the ventricles)" if same_qrs
                   else "QRS shape is not the normal one through this stretch"])
    if random_like and absent and nrm > 0.10 and same_qrs:
        e["type"] = "af"
