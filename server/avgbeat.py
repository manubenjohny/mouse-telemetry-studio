"""The average beat of a stretch: every normal beat lined up on its R peak and averaged.

The signal is not filtered (a filter would bend the slow end of the T wave); each beat only has its own
level removed. Beats are left out when the interval before or after them is irregular, when they lie in a
noisy stretch (if asked), or when their shape is unlike the others (likeness below 0.8). The marks drawn on
the average are the medians of the marks of the beats that were used.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from . import marks, quality, store

PRE, POST = 0.080, 0.170
MAX_BEATS = 3000
SHOWN = 60
MIN_CORR = 0.8
WAVES = ("Pon", "P", "Q", "S", "J", "T", "Toff")


def _r(v, n=4):
    return [None if not np.isfinite(x) else round(float(x), n) for x in v]


def average(rec: str, t0: float | None = None, t1: float | None = None, sources=None, skip: bool = False,
            keep=None) -> dict:
    """keep: optional function(R times) -> bool array, to restrict the beats further (for example light or dark hours)."""
    meta = store.get_meta(rec)
    ch = quality.ecg_channel(meta)
    fs = meta["channels"][ch]["fs"]
    if fs < 200:
        raise ValueError("No ECG channel in this recording")
    x = store.raw(rec, ch, meta)
    whole = t0 is None or t1 is None or (t1 - t0) > 7200
    T = marks._load_cached(rec) if whole else marks.load(rec, t0 - 2.0, t1 + 2.0)
    R, a = marks._beats(T, sources)
    out = {"t0": t0, "t1": t1, "unit": meta["channels"][ch].get("unit", ""), "n_window": 0, "n_used": 0}
    if R.size < 5:
        return out
    rr = np.diff(R)
    med = median_filter(rr, size=11, mode="nearest")
    reg = np.abs(rr - med) <= 0.25 * med
    ok = np.zeros(R.size, bool)
    ok[1:-1] = reg[:-1] & reg[1:]
    inside = np.ones(R.size, bool) if t0 is None or t1 is None else (R >= t0) & (R <= t1)
    if keep is not None:
        inside &= keep(R)
    out["n_window"] = int(inside.sum())
    ok &= inside
    if skip:
        ok &= ~quality.inside(rec, R)
    idx = np.flatnonzero(ok)
    if idx.size < 3:
        return out
    if idx.size > MAX_BEATS:                                  # evenly spread over the stretch
        idx = idx[np.linspace(0, idx.size - 1, MAX_BEATS).astype(int)]
    rr_med = float(np.median(rr[idx - 1]))
    pre = int(min(PRE, 0.6 * rr_med) * fs)
    post = int(max(0.060, min(POST, rr_med - 0.015)) * fs)
    pad = int(0.25 * fs)
    ri = np.round(R[idx] * fs).astype(np.int64)
    fit = (ri - pre - pad >= 0) & (ri + post + pad < len(x))
    idx, ri = idx[fit], ri[fit]
    W = np.empty((ri.size, pre + post + 1 + 2 * pad), np.float32)
    for k, i in enumerate(ri):
        W[k] = x[i - pre - pad:i + post + pad + 1]
    good = np.isfinite(W).all(axis=1)
    W, idx = W[good].astype(np.float64), idx[good]
    if W.shape[0] < 3:
        return out
    W -= np.median(W, axis=1, keepdims=True)                  # each beat's own level: most of the time the trace is near baseline
    W = W[:, pad:W.shape[1] - pad]
    tm = np.median(W, axis=0)
    Wc, tc = W - W.mean(axis=1, keepdims=True), tm - tm.mean()
    den = np.sqrt((Wc * Wc).sum(axis=1) * (tc * tc).sum())
    corr = np.where(den > 0, (Wc @ tc) / np.where(den > 0, den, 1), 0.0)
    like = corr >= MIN_CORR
    if like.sum() >= max(3, 0.3 * like.size):
        W, idx = W[like], idx[like]
    mean, sd = W.mean(axis=0), W.std(axis=0)
    mk = {}
    for lb in WAVES:
        rel = (a[lb][idx] - R[idx]) * 1000.0
        rel = rel[np.isfinite(rel)]
        if rel.size >= max(3, 0.05 * idx.size):
            q1, q2, q3 = np.percentile(rel, [25, 50, 75])
            mk[lb] = {"ms": round(float(q2), 2), "q1": round(float(q1), 2), "q3": round(float(q3), 2), "n": int(rel.size)}
    # isoelectric level: just before the P wave starts (or the very start of the window)
    p_i = int(round(pre + mk["Pon"]["ms"] / 1000.0 * fs)) if "Pon" in mk else int(0.006 * fs)
    lo = max(0, p_i - int(0.006 * fs))
    iso = float(mean[lo:max(lo + 1, p_i)].mean())
    rr_ms = float(np.median(rr[idx - 1]) * 1000.0)
    iv = {}
    if "Q" in mk and "Pon" in mk:
        iv["PR_ms"] = round(mk["Q"]["ms"] - mk["Pon"]["ms"], 1)
    if "Q" in mk and "J" in mk:
        iv["QRS_ms"] = round(mk["J"]["ms"] - mk["Q"]["ms"], 1)
    if "Q" in mk and "Toff" in mk:
        iv["QT_ms"] = round(mk["Toff"]["ms"] - mk["Q"]["ms"], 1)
        iv["QTc_ms"] = round(float(iv["QT_ms"] / np.sqrt(rr_ms / 100.0)), 1)
    pick = np.linspace(0, W.shape[0] - 1, min(SHOWN, W.shape[0])).astype(int)
    out.update({"fs": fs, "x0_ms": -pre / fs * 1000.0, "dt_ms": 1000.0 / fs, "mean": _r(mean - iso), "sd": _r(sd),
                "beats": [_r(W[k] - iso, 3) for k in pick], "n_used": int(W.shape[0]),
                "rr_ms": round(rr_ms, 1), "hr": round(60000.0 / rr_ms, 0), "marks": mk, "intervals": iv,
                "skipped_noise": bool(skip)})
    return out
