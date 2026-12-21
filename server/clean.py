"""Cleaned versions of a signal for display. The stored recording is never changed.

What the noise in telemetry ECG looks like (measured on the lab's DSI recordings):
there is no mains (50/60 Hz) line. The noise is broadband from about 20 Hz up to the
transmitter's ~190 Hz bandwidth and grows several-fold when the animal moves, i.e. it
is mostly skeletal-muscle activity, plus slow baseline drift below a few Hz. Because
it is band-limited it looks like a regular fast ripple. The QRS occupies the same
frequencies, so no filter can remove the ripple without also blunting the QRS.

Modes
    baseline  remove slow drift only (1 Hz zero-phase high-pass). Does not alter wave shapes.
    smooth    baseline + zero-phase low-pass at SMOOTH_HZ. Less ripple, but R is lower and QRS wider.
    average   baseline + each beat replaced by the median of itself and its neighbours, aligned on
              the R mark. Noise is unrelated to the heartbeat, so it averages away while the beat
              shape stays sharp. Beats that do not look like their neighbours (ectopic beats,
              artefacts) are left as recorded, so they stay visible.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import marks, store

MODES = ("baseline", "smooth", "average")
MAX_S = 300.0          # longest stretch cleaned on the fly
SMOOTH_HZ = 100.0
K = 7                  # neighbours on each side for beat averaging
PAD_S = 4.0
MIN_CORR = 0.8


def _hp(x: np.ndarray, fs: float) -> np.ndarray:
    if x.size < 64:
        return x - np.median(x)
    return signal.sosfiltfilt(signal.butter(2, 1.0, "hp", fs=fs, output="sos"), x)


def average_beats(hp: np.ndarray, r: np.ndarray, fs: float, k: int = K) -> tuple[np.ndarray, int, int]:
    """Replace each beat in hp by the median of similar neighbouring beats. Returns (signal, averaged, kept as recorded)."""
    out = hp.copy()
    n, nb = hp.size, r.size
    if nb < 5:
        return out, 0, 0
    rr = np.diff(r)
    cap_pre, cap_post = int(0.15 * fs), int(0.20 * fs)
    q = int(0.015 * fs)
    done = kept = 0
    for j in range(1, nb - 1):
        pre = min(int(rr[j - 1] * 0.5), cap_pre)
        post = min(int(rr[j] * 0.5), cap_post)
        if r[j] - pre < 0 or r[j] + post > n:
            continue
        lo, hi = max(1, j - k), min(nb - 1, j + k + 1)
        nb_idx = [i for i in range(lo, hi)
                  if abs(rr[i - 1] - rr[j - 1]) <= 0.15 * rr[j - 1] and r[i] - pre >= 0 and r[i] + post <= n]
        if len(nb_idx) < 4:
            kept += 1
            continue
        seg = np.stack([hp[r[i] - pre:r[i] + post] for i in nb_idx])
        tmpl = np.median(seg, axis=0)
        own = hp[r[j] - pre:r[j] + post]
        a, b = own[max(0, pre - q):pre + q], tmpl[max(0, pre - q):pre + q]
        a, b = a - a.mean(), b - b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        if den <= 0 or (a * b).sum() / den < MIN_CORR:
            kept += 1                       # unusual beat: leave it exactly as recorded
            continue
        out[r[j] - pre:r[j] + post] = tmpl
        done += 1
    return out, done, kept


def cleaned(rec: str, ch: int, s0: int, s1: int, mode: str, meta: dict | None = None) -> tuple[np.ndarray, dict]:
    """Cleaned samples s0..s1 of a channel, plus a note on what was done."""
    meta = meta or store.get_meta(rec)
    fs = meta["channels"][ch]["fs"]
    x = store.raw(rec, ch, meta)
    pad = int(PAD_S * fs)
    a, b = max(0, s0 - pad), min(len(x), s1 + pad)
    seg = np.nan_to_num(np.asarray(x[a:b], dtype=np.float64))
    hp = _hp(seg, fs)
    info = {"mode": mode}
    if mode == "smooth" and fs > 2.5 * SMOOTH_HZ:
        hp = signal.sosfiltfilt(signal.butter(4, SMOOTH_HZ, "lp", fs=fs, output="sos"), hp)
    elif mode == "average":
        T = {("R", s): marks.times(rec, "R", s, a / fs, b / fs) for s in marks.SOURCES}
        r = np.round(marks._merge_r(T) * fs).astype(np.int64) - a
        hp, done, kept = average_beats(hp, r[(r >= 0) & (r < hp.size)], fs)
        info.update(averaged=done, kept=kept)
    return hp[s0 - a:s1 - a].astype(np.float32), info


def window(rec: str, ch: int, t0: float, t1: float, px: int, mode: str):
    """Like store.window but cleaned. Returns None if the stretch is too long to clean on the fly."""
    meta = store.get_meta(rec)
    c = meta["channels"][ch]
    fs, n = c["fs"], c["n"]
    if mode not in MODES or (t1 - t0) > MAX_S or fs < 100:
        return None
    px = max(16, min(int(px), 8192))
    s0 = max(0, min(n, int(np.floor(t0 * fs))))
    s1 = max(0, min(n, int(np.ceil(t1 * fs)) + 1))
    if s1 - s0 <= 0:
        return None
    y, info = cleaned(rec, ch, s0, s1, mode, meta)
    if y.size <= 2 * px:
        return "raw", s0 / fs, 1 / fs, y, info
    g = int(np.ceil(y.size / px))
    padn = (-y.size) % g
    if padn:
        y = np.concatenate([y, np.full(padn, y[-1], np.float32)])
    y = y.reshape(-1, g)
    out = np.empty(y.shape[0] * 2, np.float32)
    out[0::2], out[1::2] = y.min(axis=1), y.max(axis=1)
    return "minmax", s0 / fs, g / fs, out, info
