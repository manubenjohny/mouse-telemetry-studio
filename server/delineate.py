"""Re-mark the waves of every beat from the signal itself.

Given R peaks, this places QRS onset (Q), S, QRS end (J), J-wave peak (Jw),
T peak / T end and P onset / P peak, and writes them as source='auto'.
Manual marks are never changed, and beats a person already marked are skipped
for that mark type.

Method (all rule-based, no learning yet):
  QRS marks  per beat, from the high-passed signal:
      Q   last point before R where the slope has been flat for 2 samples
      S   deepest point opposite to R within 12 ms after R
      J   first return to the isoelectric level after S (PR-segment level)
  Jw         largest same-side-as-R deflection within 15 ms after J
  P and T    too small to mark beat by beat, so each beat is averaged with
             its 10 neighbours on either side (aligned on R) and lightly
             smoothed first. T is taken as the deflection after the J wave
             (opposite to it when a J wave is present) and T end as its
             return to within 10% of baseline. P is the largest deflection
             in the window before Q; P onset is where its upslope flattens.
  Small waves are only marked when they clear a noise threshold.

These conventions are choices, not facts; change them here if your lab's
differ (for example QRS end at the J-wave peak instead of the baseline
crossing).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from . import detect, marks, store

OUT_LABELS = ["Pon", "P", "Q", "S", "J", "Jw", "T", "Toff"]
K = 10            # neighbours averaged on each side for P and T
MAX_CHUNK_S = 240


END_FRAC = 0.20
END_FLOOR = 0.2


def _first(cond: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: first column in [lo, hi) where cond is true -> (col, found)."""
    col = np.arange(cond.shape[1])[None, :]
    f = cond & (col >= lo[:, None]) & (col < hi[:, None])
    return f.argmax(1), f.any(1)


def _last(cond: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    col = np.arange(cond.shape[1])[None, :]
    f = cond & (col >= lo[:, None]) & (col < hi[:, None])
    return cond.shape[1] - 1 - f[:, ::-1].argmax(1), f.any(1)


def _argmax(val: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row: column of the largest value in [lo, hi) -> (col, value, window non-empty)."""
    col = np.arange(val.shape[1])[None, :]
    m = (col >= lo[:, None]) & (col < hi[:, None])
    v = np.where(m, val, -np.inf)
    j = v.argmax(1)
    return j, np.take_along_axis(val, j[:, None], 1)[:, 0], m.any(1)


def _rollmean(W: np.ndarray, k: int) -> np.ndarray:
    n = W.shape[0]
    c = np.vstack([np.zeros((1, W.shape[1])), np.cumsum(W, axis=0)])
    i = np.arange(n)
    lo, hi = np.maximum(i - k, 0), np.minimum(i + k + 1, n)
    return (c[hi] - c[lo]) / (hi - lo)[:, None]


def _pick(W: np.ndarray, j: np.ndarray) -> np.ndarray:
    return np.take_along_axis(W, np.clip(j, 0, W.shape[1] - 1)[:, None], 1)[:, 0]


def delineate(x, fs: float, r: np.ndarray, jwave: bool = True) -> dict[str, np.ndarray]:
    """x: signal (array-like), r: sorted R sample indices. Returns label -> sample index per beat (NaN = not marked)."""
    P = lambda ms: max(1, int(round(ms * fs / 1000.0)))
    PRE, POST = P(90), P(170)        # long enough after R to follow a slow T-wave tail at low heart rates
    L = PRE + POST
    n = r.size
    out = {lb: np.full(n, np.nan) for lb in OUT_LABELS}
    if n < 3:
        return out
    rr = np.diff(r).astype(float)
    med = float(np.median(rr))
    rr_prev = np.concatenate([[med], rr])
    rr_next = np.concatenate([rr, [med]])
    sos = butter(2, 1.5, btype="high", fs=fs, output="sos")
    pad = int(fs)
    offs = np.arange(-PRE, POST)

    a = 0
    while a < n:
        b = min(a + 3000, n)
        while b - a > 1 and (r[b - 1] - r[a]) > MAX_CHUNK_S * fs:
            b = a + (b - a) // 2
        ca, cb = max(0, a - K), min(n, b + K)            # with context beats
        lo = max(0, int(r[ca]) - PRE - pad)
        hi = min(len(x), int(r[cb - 1]) + POST + pad)
        seg = np.nan_to_num(np.asarray(x[lo:hi], dtype=np.float64))
        if seg.size < 4 * L:
            a = b
            continue
        xf = sosfiltfilt(sos, seg)
        xl = uniform_filter1d(uniform_filter1d(xf, P(4)), P(4))   # smoothing with no overshoot
        loc = r[ca:cb] - lo
        ok_win = (loc - PRE >= 0) & (loc + POST <= seg.size)
        idx = np.clip(loc[:, None] + offs[None, :], 0, seg.size - 1)
        Wq, Wl = xf[idx], xl[idx]
        m = Wq.shape[0]
        c0 = np.full(m, PRE)
        rp, rn = rr_prev[ca:cb], rr_next[ca:cb]

        # --- QRS, per beat ---
        base = np.median(Wq[:, PRE - P(30):PRE - P(10)], axis=1)
        pol = np.where(Wq[:, PRE] - base >= 0, 1.0, -1.0)
        D = np.diff(Wq, axis=1, append=Wq[:, -1:])
        dmax = np.abs(D[:, PRE - P(8):PRE + P(12)]).max(1)
        low = np.abs(D) < 0.12 * dmax[:, None]
        flat_before = np.zeros_like(low)
        flat_before[:, 2:] = low[:, 1:-1] & low[:, :-2]            # the two slopes just before this column
        # QRS start. Find the first steep slope of the QRS (the first point that is a quarter of the QRS
        # height away from baseline), walk back down that slope to its foot, and then:
        #   - if the foot is the bottom of a small dip before the upstroke, QRS start is where that dip
        #     begins to leave the baseline;
        #   - otherwise QRS start is the foot itself.
        # Everything is searched within a few ms of the upstroke, so noise or ripple earlier in the PR
        # segment cannot pull the mark early.
        noise0 = 1.4826 * np.median(np.abs(np.diff(Wq[:, :PRE - P(20)], axis=1))) / np.sqrt(2)
        qamp0 = np.ptp(Wq[:, PRE - P(8):PRE + P(12)], axis=1)
        dev0 = Wq - base[:, None]
        up, okq = _first(np.abs(dev0) >= 0.25 * qamp0[:, None], c0 - P(12), c0 + 1)
        up = np.where(okq, up, c0)
        sgn = np.where(_pick(dev0, up) >= 0, 1.0, -1.0)
        still, okk = _last(sgn[:, None] * D <= 0, up - P(6), up)          # last step that is not part of the upstroke
        foot = np.where(okk, still + 1, up - P(6))
        depth = -sgn * _pick(dev0, foot)
        isdip = depth > np.maximum(0.02 * qamp0, 1.5 * noise0)
        q3, okq3 = _last(-sgn[:, None] * dev0 <= 0.2 * depth[:, None], foot - P(5), foot)
        q = np.where(isdip, np.where(okq3, q3, foot - P(3)), foot)
        okq = np.ones(m, bool)
        # each beat's own PR-segment level is removed before neighbours are averaged,
        # so breathing-related baseline wander does not leak into P and T
        pr = np.clip(q[:, None] + np.arange(-P(5), 0)[None, :], 0, L - 1)
        Wl = Wl - np.mean(np.take_along_axis(Wl, pr, 1), 1)[:, None]
        Aq = _rollmean(Wq - np.mean(np.take_along_axis(Wq, pr, 1), 1)[:, None], K)
        A = _rollmean(Wl, K)
        iso = np.mean(np.take_along_axis(Wq, np.clip(q[:, None] + np.arange(-P(5), 0)[None, :], 0, L - 1), 1), 1)
        dev = pol[:, None] * (Wq - iso[:, None])
        qamp = np.ptp(Wq[:, PRE - P(8):PRE + P(12)], axis=1)
        ramp = dev[:, PRE]
        noise_q = noise0
        gate_q = np.maximum(0.05 * qamp, 4 * noise_q / np.sqrt(2 * K + 1))

        s, sval, _ = _argmax(-dev, c0 + 1, c0 + P(12) + 1)
        oks = sval > np.maximum(0.05 * qamp, 3 * noise_q)
        start = np.where(oks, s, c0)
        back = np.where(oks[:, None], dev >= 0, dev <= 0.1 * ramp[:, None])
        j, okj = _first(back, start + 1, start + P(15) + 1)
        flat_after = np.zeros_like(low)
        flat_after[:, :-1] = low[:, :-1] & low[:, 1:]
        j2, okj2 = _first(flat_after, start + 1, start + P(20) + 1)
        j = np.where(okj, j, j2)
        okj = okj | okj2

        # --- J wave, from the neighbour-averaged broadband beat ---
        isoA = np.mean(np.take_along_axis(Aq, np.clip(q[:, None] + np.arange(-P(5), 0)[None, :], 0, L - 1), 1), 1)
        devA = pol[:, None] * (Aq - isoA[:, None])
        jw_hi = j + P(15) + 1
        jw, jwamp, _ = _argmax(devA, j + 1, jw_hi)
        okjw = okj & (jwamp > gate_q) & (jw < jw_hi - 1) & bool(jwave)

        # --- P, from the neighbour-averaged smoothed beat ---
        isoL = np.mean(np.take_along_axis(A, np.clip(q[:, None] + np.arange(-P(5), 0)[None, :], 0, L - 1), 1), 1)
        devL = A - isoL[:, None]
        near = slice(0, PRE + P(110))               # noise is judged around the beat itself, not out where the next beat falls
        noise_l = 1.4826 * np.median(np.abs(Wl[:, near] - A[:, near])) / np.sqrt(2 * K + 1)
        gate_l = np.maximum(4 * noise_l, 0.02 * np.median(qamp))
        p_lo = np.maximum(q - np.minimum(0.6 * rp, P(70)).astype(int), 1)
        p_hi = q - P(6)
        pp, pabs, hasp = _argmax(np.abs(devL), p_lo, p_hi)
        psign = np.where(_pick(devL, pp) >= 0, 1.0, -1.0)
        okp = hasp & (pabs > gate_l) & (pp > p_lo) & (pp < p_hi - 1)
        SA = psign[:, None] * np.diff(A, axis=1, append=A[:, -1:])
        _, upmax, _ = _argmax(SA, pp - P(15), pp)
        flatp = np.zeros(SA.shape, bool)
        lowp = SA < 0.15 * upmax[:, None]
        flatp[:, 2:] = lowp[:, 1:-1] & lowp[:, :-2]
        pon, okpon = _last(flatp, np.maximum(pp - P(25), 1), pp)
        okpon &= okp

        # --- T, from the neighbour-averaged smoothed beat ---
        t_lo = np.where(okjw, jw + P(3), np.where(okj, j + P(4), c0 + P(12)))
        t_hi = np.minimum(c0 + np.minimum(0.6 * rn, P(80)).astype(int), L - 1)
        tp_neg, v_neg, has = _argmax(-pol[:, None] * devL, t_lo, t_hi)   # opposite to R / J wave
        tp_pos, v_pos, _ = _argmax(pol[:, None] * devL, t_lo, t_hi)
        use_neg = okjw | (v_neg >= v_pos)
        tp = np.where(use_neg, tp_neg, tp_pos)
        tamp = np.where(use_neg, v_neg, v_pos)
        tsign = np.where(use_neg, -pol, pol)
        okt = has & (tamp > gate_l) & (tp > t_lo) & (tp < t_hi - 1)
        tdev = tsign[:, None] * devL
        # T end = return to the isoelectric line. The line used is the TP segment (the quiet stretch
        # between the end of T and the next P wave), read just before this beat's own P onset; the PR
        # segment sits slightly off it, which made T end wait for the next P wave. If P was not found,
        # the PR-segment level is used as before.
        # Where this beat's P onset was not found (small P, noise), the TP segment is read at the place P
        # onset usually falls in the neighbouring beats, so T end does not depend on finding every P.
        if okpon.sum() >= 5:
            pon_tp = np.where(okpon, pon, c0 + int(np.median((pon - c0)[okpon])))
            has_tp = np.ones(m, bool)
        else:
            pon_tp, has_tp = pon, okpon
        tpseg = np.clip(pon_tp[:, None] + np.arange(-P(9), -P(2))[None, :], 0, L - 1)
        iso_tp = np.where(has_tp, np.mean(np.take_along_axis(A, tpseg, 1), 1), isoL)
        tdev_tp = tsign[:, None] * (A - iso_tp[:, None])
        tamp_tp = _pick(tdev_tp, tp)
        # "Returned" means it stays there: the average over the next 8 ms must be within 10% of the T
        # height, so a slow tail that noise briefly pushes across the line is not taken for the end.
        # The search may run on past the T-peak window, up to where the next beat's P wave is due.
        ahead = np.stack([np.roll(tdev_tp, -k, axis=1) for k in range(P(4))]).mean(axis=0)
        # The search stops short of the next beat's P wave (otherwise the P upstroke itself would be
        # taken as "back at the line"); if T has not returned by then, no T end is marked for that beat.
        p_back = int(np.median((c0 - pon)[okpon])) if okpon.sum() >= 5 else P(45)
        end_hi = np.minimum(np.maximum(t_hi + P(10), c0 + np.minimum(rn - p_back - P(8), P(150)).astype(int)), L - P(8))
        end_hi = np.minimum(end_hi, c0 + (rn - p_back - P(8)).astype(int))
        # T end = where the T wave has come back to within END_FRAC of its height from the isoelectric
        # line and stays there (average of the next 4 ms). END_FRAC was set from the lab's own hand-placed
        # T ends (72 beats in three animals, Dec 2026): 0.20 puts ours a median 0 ms and typically 6 ms
        # from theirs; 0.10 ran about 11 ms late because it followed the slow tail after the T wave.
        level = np.maximum(END_FRAC * np.maximum(tamp_tp, 0), END_FLOOR * gate_l)
        toff, oktoff = _first(ahead <= level[:, None], tp + 1, end_hi)
        oktoff &= okt & (tamp_tp > 0.5 * gate_l)

        # --- keep the core beats of this chunk ---
        core = slice(a - ca, b - ca)
        res = {"Q": (q, okq), "S": (s, oks), "J": (j, okj), "Jw": (jw, okjw), "T": (tp, okt),
               "Toff": (toff, oktoff), "P": (pp, okp), "Pon": (pon, okpon)}
        for lb, (col, ok) in res.items():
            v = (r[ca:cb] + col - PRE).astype(float)
            v[~(ok & ok_win)] = np.nan
            out[lb][a:b] = v[core]
        a = b
    return out


GRID_S = 30.0     # beats are always worked out in the same fixed 30-second blocks of the recording


def by_block(x, fs: float, ri: np.ndarray, want: np.ndarray, jwave: bool = True) -> dict[str, np.ndarray]:
    """delineate() for the beats ticked in 'want', one fixed block of the recording at a time (each with K
    beats of context either side). The thresholds depend on the beats analysed together, so analysing by
    fixed blocks gives a beat the same marks whether one beat, the screen or the whole recording was asked for.
    ri must hold every beat of the blocks concerned plus the context beats."""
    out = {lb: np.full(ri.size, np.nan) for lb in OUT_LABELS}
    blk = ri // int(round(GRID_S * fs))
    for b in np.unique(blk[want]):
        a, e = int(np.searchsorted(blk, b)), int(np.searchsorted(blk, b, side="right"))
        ca, cb = max(0, a - K), min(ri.size, e + K)
        if cb - ca < 3:
            continue
        res = delineate(x, fs, ri[ca:cb], jwave=jwave)
        for lb in OUT_LABELS:
            out[lb][a:e] = res[lb][a - ca:e - ca]
    return out


def block_range(t0: float, t1: float) -> tuple[float, float]:
    return float(np.floor(t0 / GRID_S) * GRID_S), float(np.ceil(t1 / GRID_S) * GRID_S)


def remark(rec: str, ch: int = 0, t0: float | None = None, t1: float | None = None,
           anchor: str = "existing", polarity: int = 0, jwave: bool = True, beat: float | None = None) -> dict:
    with marks.batch(rec):                    # all the changes of one re-mark are written to disk once
        return _remark(rec, ch, t0, t1, anchor, polarity, jwave, beat)


def _remark(rec: str, ch: int = 0, t0: float | None = None, t1: float | None = None,
            anchor: str = "existing", polarity: int = 0, jwave: bool = True, beat: float | None = None) -> dict:
    """Re-mark waves between t0 and t1 (whole recording if omitted).

    anchor 'existing' uses the R marks already there (manual, then auto, then
    Ponemah); 'detect' first finds R peaks with our own detector.
    """
    meta = store.get_meta(rec)
    fs = meta["channels"][ch]["fs"]
    if fs < 200:
        raise ValueError("Pick the ECG channel first (this one is sampled too slowly)")
    x = store.raw(rec, ch, meta)
    new_r = 0
    if anchor == "detect":
        detect.detect_r(rec, ch, polarity=polarity, avoid=("manual",), t0=t0, t1=t1)
        R = marks.merged_r(rec, ("manual", "auto"))
    elif t0 is not None and t1 is not None and t1 - t0 < 600:
        # a short stretch (one beat, what is on screen): read only the beats around it, so it is instant
        g0, g1 = block_range(t0, t1)
        R = marks._merge_r(marks.load(rec, g0 - 5.0, g1 + 5.0))
        # Beats here with no R mark at all (for example after all marks in the stretch were removed):
        # find their R peaks first, so there is something to mark the waves from.
        i0s = max(0, int((t0 - 2.0) * fs))
        found = (detect.find_r(np.asarray(x[i0s:min(len(x), int((t1 + 2.0) * fs))], dtype=float), fs, polarity=polarity) + i0s) / fs
        found = found[(found >= t0) & (found <= t1)]
        if R.size and found.size:
            found = found[np.abs(found[:, None] - R[None, :]).min(axis=1) > 0.010]
        if beat is not None and found.size:               # one beat only: just the peak nearest the cursor,
            k = int(np.argmin(np.abs(found - beat)))       # and only if no marked beat is nearer
            found = found[k:k + 1] if (not R.size or np.abs(R - beat).min() > abs(found[k] - beat)) else found[:0]
        new_r = int(found.size)
        if new_r:
            marks.bulk_add(rec, found, "R", "auto")
            R = np.sort(np.concatenate([R, found]))
    else:
        R = marks.merged_r(rec)
    if R.size < 3:
        raise ValueError("No R peak is marked near the cursor. Press R on the peak to place one, then try again" if beat is not None
                         else "No R peaks to anchor on: choose 'find R peaks ourselves'")
    lo = 0.0 if t0 is None else t0
    hi = meta["duration"] if t1 is None else t1
    # every beat of the fixed blocks the range touches, plus context beats either side
    g0, g1 = block_range(lo, hi)
    i0 = max(0, int(np.searchsorted(R, g0)) - K - 1)
    i1 = min(R.size, int(np.searchsorted(R, g1, side="right")) + K + 1)
    Rs = R[i0:i1]
    if Rs.size < 3:
        raise ValueError("Fewer than 3 beats in this range")
    inside = (Rs >= lo) & (Rs <= hi)
    want = inside
    if beat is not None and inside.any():
        want = np.zeros(Rs.size, bool)
        want[int(np.argmin(np.where(inside, np.abs(Rs - beat), np.inf)))] = True
    res = by_block(x, fs, np.round(Rs * fs).astype(np.int64), want, jwave=jwave)
    if beat is not None:                               # just the beat nearest this time
        if not inside.any():
            raise ValueError("No beat here: there is no R mark close to the cursor")
        k = int(np.argmin(np.where(inside, np.abs(Rs - beat), np.inf)))
        inside = np.zeros(Rs.size, bool)
        inside[k] = True
    # Clear only the marks that belong to the beats being re-marked (halfway to the neighbours at most),
    # so the beats just outside the stretch keep theirs.
    if inside.any():
        k0, k1 = int(np.flatnonzero(inside)[0]), int(np.flatnonzero(inside)[-1])
        lo, hi = float(Rs[k0]), float(Rs[k1])
        pre = min(marks.MAX_PRE, 0.5 * (Rs[k0] - Rs[k0 - 1])) if k0 > 0 else marks.MAX_PRE
        post = min(marks.MAX_POST, (Rs[k1 + 1] - Rs[k1]) - 0.5 * min(marks.MAX_PRE, Rs[k1 + 1] - Rs[k1])) if k1 + 1 < Rs.size else marks.MAX_POST
    else:
        pre, post = marks.MAX_PRE, marks.MAX_POST

    labels = [lb for lb in OUT_LABELS if jwave or lb != "Jw"]
    marks.clear(rec, source="auto", labels=OUT_LABELS, t0=lo - pre, t1=hi + post)
    report = {"beats": int(inside.sum()), "marked": {}, "kept": {}, "new_r": new_r, "t": float(Rs[inside][0]) if inside.any() else None}
    for lb in labels:
        t = res[lb] / fs
        keep = inside & np.isfinite(t)
        manual = marks.assign(Rs, marks.times(rec, lb, "manual", float(Rs[0]) - 1.0, float(Rs[-1]) + 1.0), lb in marks.PRE)
        report["kept"][lb] = int((inside & np.isfinite(manual)).sum())      # beats where the hand mark was kept instead
        keep &= ~np.isfinite(manual)
        marks.bulk_add(rec, t[keep], lb, "auto")
        report["marked"][lb] = int(keep.sum())
    return report
