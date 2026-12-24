"""Classical auto-annotation.

detect_r   - R-peak detection tuned for mouse heart rates (300-900 bpm).
propagate  - copy the other fiducials (P, Q, S, J, T ...) onto every beat
             using the median offset from R in the beats a person annotated.

Both write marks with source='auto' and never touch manual marks.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from . import marks, store


def snap_r(x: np.ndarray, i: int, fs: float) -> int:
    """Move index i to the largest deflection within +-4 ms."""
    w, wb = max(1, int(0.004 * fs)), max(2, int(0.015 * fs))
    a, b = max(0, i - w), min(len(x), i + w + 1)
    base = float(np.median(x[max(0, i - wb): min(len(x), i + wb + 1)]))
    return a + int(np.argmax(np.abs(np.asarray(x[a:b]) - base)))


REF_WIN_S = 0.4
MIN_STANDOUT = 30.0


def find_r(x, fs: float, chunk_s: float = 60.0, polarity: int = 0) -> np.ndarray:
    """Return R-peak sample indices. polarity +1/-1 forces upward/downward peaks; 0 picks the larger."""
    if fs < 200:
        raise ValueError(f"Sample rate {fs:g} Hz is too low for mouse R-peak detection")
    sos = butter(3, [30.0, min(250.0, 0.45 * fs)], btype="band", fs=fs, output="sos")
    n = len(x)
    step, ov = int(chunk_s * fs), int(0.5 * fs)
    dist = max(1, int(0.045 * fs))           # refractory: max ~1300 bpm
    w1, w2 = max(1, int(0.005 * fs)), max(1, int(0.002 * fs))
    smooth = max(1, int(0.006 * fs)) | 1
    out = []
    pol = float(polarity)
    for a in range(0, n, step):
        lo, hi = max(0, a - ov), min(n, a + step + ov)
        seg = np.nan_to_num(np.asarray(x[lo:hi], dtype=np.float64))
        if seg.size < 10 * dist:
            continue
        y = sosfiltfilt(sos, seg)
        env = uniform_filter1d(y * y, size=smooth)
        cand, _ = find_peaks(env, distance=dist)
        if cand.size < 3:
            continue
        h = env[cand]
        # The height of a normal beat here: the tallest peak in each 0.4 s of signal, and of those the middle of
        # the upper half. (Taking it from all peaks only works when the heart is fast: at a slow heart rate most
        # peaks are noise between the beats, the "typical peak" is then noise, and noise gets counted as beats.)
        blk = max(1, int(REF_WIN_S * fs))
        m = env[:env.size // blk * blk].reshape(-1, blk).max(axis=1) if env.size >= blk else h
        ref = np.median(m[m >= np.median(m)])
        # No heartbeat signal at all (transmitter off or out of range: a flat or noise-only trace): the tallest
        # peaks are then barely above the rest. Real beats stand out several hundred-fold (190 to 22,000 in the
        # lab's recordings; 8 to 9 in stretches with no signal), so nothing is marked below MIN_STANDOUT.
        floor = float(np.median(env))
        if not ref > MIN_STANDOUT * floor:
            continue
        cand = cand[h > 0.3 * ref]
        cand = cand[(cand >= w1 + w2) & (cand < seg.size - w1 - w2)]
        if not cand.size:
            continue
        # refine: extreme of the filtered signal, then of the raw signal
        win = y[cand[:, None] + np.arange(-w1, w1 + 1)[None, :]]
        if pol == 0.0:
            pol = 1.0 if np.median(win.max(axis=1) + win.min(axis=1)) >= 0 else -1.0
        cand = cand + np.argmax(pol * win, axis=1) - w1
        win = seg[cand[:, None] + np.arange(-w2, w2 + 1)[None, :]]
        cand = cand + np.argmax(pol * win, axis=1) - w2
        g = cand + lo
        out.append(g[(g >= a) & (g < a + step)])
    if not out:
        return np.zeros(0, np.int64)
    r = np.unique(np.concatenate(out))
    return r[np.concatenate([[True], np.diff(r) >= dist])]


def detect_r(rec: str, ch: int, polarity: int = 0, avoid: tuple | None = None,
             t0: float | None = None, t1: float | None = None) -> dict:
    """Find R peaks and store them as 'auto'. Peaks within 10 ms of an R from
    the 'avoid' sources (default: manual and Ponemah) are not duplicated."""
    meta = store.get_meta(rec)
    fs = meta["channels"][ch]["fs"]
    x = store.raw(rec, ch, meta)
    a = 0 if t0 is None else max(0, int((t0 - 2.0) * fs))
    b = len(x) if t1 is None else min(len(x), int((t1 + 2.0) * fs))
    r = (find_r(x[a:b], fs, polarity=polarity) + a) / fs
    if t0 is not None or t1 is not None:
        lo, hi = (0.0 if t0 is None else t0), (meta["duration"] if t1 is None else t1)
        r = r[(r >= lo) & (r <= hi)]
        marks.clear(rec, source="auto", labels=["R"], t0=lo, t1=hi)
    else:
        marks.clear(rec, source="auto", labels=["R"])
    avoid = avoid or ("manual", "ponemah")
    manual = np.sort(np.concatenate([marks.times(rec, "R", s) for s in avoid]))
    if manual.size and r.size:
        i = np.clip(np.searchsorted(manual, r), 1, manual.size - 1) if manual.size > 1 else np.zeros(r.size, int)
        near = np.minimum(np.abs(r - manual[i]), np.abs(r - manual[i - 1])) if manual.size > 1 else np.abs(r - manual[0])
        r = r[near > 0.010]
    marks.bulk_add(rec, r, "R", "auto")
    return {"added": int(r.size), "kept_manual": int(manual.size)}


def propagate(rec: str) -> dict:
    R = marks.merged_r(rec)
    if R.size < 2:
        raise ValueError("Need R peaks first: run R detection or mark some R peaks")
    report = {}
    # Look first, change afterwards: with no hand-marked example nothing may be removed.
    examples = {lb: marks.assign(R, marks.times(rec, lb, "manual"), lb in marks.PRE) for lb in marks.PRE + marks.POST}
    if not any(np.isfinite(v).any() for v in examples.values()):
        raise ValueError("Annotate at least one full beat by hand first (P, Q, S, J, T ...). Nothing was changed.")
    for lb in marks.PRE + marks.POST:
        pre = lb in marks.PRE
        man = examples[lb]
        have = np.isfinite(man)
        if not have.any():
            continue                              # no example of this wave: its automatic marks stay as they are
        marks.clear(rec, source="auto", labels=[lb])
        off = float(np.median(man[have] - R[have]))
        # only fill beats that have no mark of this type from any source
        idx = np.flatnonzero(~np.isfinite(marks.assign(R, marks.times(rec, lb), pre)))
        new = R[idx] + off
        # stay inside the beat: after the previous R / before the next R
        if pre:
            prev = np.where(idx > 0, R[np.maximum(idx - 1, 0)], -np.inf)
            ok = new > prev + 0.004
        else:
            nxt = np.where(idx < R.size - 1, R[np.minimum(idx + 1, R.size - 1)], np.inf)
            ok = new < nxt - 0.004
        ok &= new >= 0
        marks.bulk_add(rec, new[ok], lb, "auto")
        report[lb] = {"examples": int(have.sum()), "offset_ms": off * 1000.0, "added": int(ok.sum())}
    if not report:
        raise ValueError("Annotate at least one full beat by hand first (P, Q, S, J, T ...)")
    return report
