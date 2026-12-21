"""Signal quality: which stretches of the ECG are too noisy, too weak or missing to be measured.

Judged in consecutive 2-second pieces:

    lost     more than 20% of the samples are missing (telemetry dropout)
    nobeats  there is signal but fewer than 4 beats were found (under 120 bpm: flat or unreadable signal)
    noisy    at least 30% of the beats differ from the normal beat of their 10 seconds by more than
             10% of the QRS size (movement, muscle, artefact)

It uses the R peaks stored at the time (any source). The result is stored beside the recording
(analysis/quality.json) and is calculated once; "Analyse" calculates it again.
Measurements, trends and the report leave the beats of these stretches out when asked to.
"""
from __future__ import annotations

import json
import threading
import time

import numpy as np
from scipy import signal

from . import store

BIN = 2.0              # stretches are judged in pieces this long
TPL_S = 10.0           # the normal beat is taken from this much signal at a time
CHUNK_S = 600.0
LOST = 0.20            # share of missing samples
BEAT_NOISE = 0.10      # a beat is disturbed when what differs from the normal beat exceeds this share of the QRS size
BAD_SHARE = 0.30       # share of disturbed beats that makes a piece noisy
MIN_BEATS = 4          # fewer beats than this in a piece with signal (under 120 bpm): no clear beats
JOIN_S = 2.0
ALGO = 2
REASONS = {"lost": "signal lost", "nobeats": "no clear beats", "noisy": "too noisy"}

_mem: dict = {}
_lock = threading.Lock()


def ecg_channel(meta: dict) -> int:
    return next((i for i, c in enumerate(meta["channels"]) if "ecg" in c["name"].lower() or "ekg" in c["name"].lower()), 0)


def measure(rec: str, R: np.ndarray, ch: int | None = None) -> dict:
    """For each beat: how much it differs from the normal beat of its 10 seconds, as a share of the QRS size
    (window 35 ms before to 50 ms after R, so the next beat never falls inside). Also the share of missing samples per piece."""
    meta = store.get_meta(rec)
    ch = ecg_channel(meta) if ch is None else ch
    fs = meta["channels"][ch]["fs"]
    x = store.raw(rec, ch, meta)
    nb = int(np.ceil(len(x) / fs / BIN))
    per, tpl = int(round(BIN * fs)), int(round(TPL_S * fs))
    lost = np.ones(nb)
    ri = np.round(R * fs).astype(np.int64)
    resid, size = np.full(R.size, np.nan), np.full(R.size, np.nan)
    sos = signal.butter(2, [3, min(250, fs * 0.45)], "bp", fs=fs, output="sos")
    pre, post = int(0.035 * fs), int(0.050 * fs)
    offs = np.arange(-pre, post)
    step, pad = int(CHUNK_S * fs), int(fs)
    for a in range(0, len(x), step):
        b = min(len(x), a + step)
        s0, s1 = max(0, a - pad), min(len(x), b + pad)
        raw = np.asarray(x[s0:s1], dtype=np.float64)
        gone = ~np.isfinite(raw)
        f = signal.sosfiltfilt(sos, np.where(gone, 0.0, raw))
        g = gone[a - s0:a - s0 + (b - a)]
        m = g.size // per
        if m:
            lost[a // per:a // per + m] = g[:m * per].reshape(m, per).mean(axis=1)
        if g.size > m * per:
            lost[a // per + m] = g[m * per:].mean()
        lo, hi = np.searchsorted(ri, [a, b])
        idx = ri[lo:hi]
        ok = (idx - s0 >= pre) & (idx - s0 + post < f.size)
        sel = np.arange(lo, hi)[ok]
        idx = idx[ok]
        grp = idx // tpl
        for k in np.unique(grp):
            w = grp == k
            if w.sum() < 8:
                continue
            W = f[(idx[w] - s0)[:, None] + offs[None, :]]
            tm = np.median(W, axis=0)
            resid[sel[w]] = (W - tm).std(axis=1)
            size[sel[w]] = np.ptp(tm)
    return {"lost": lost, "resid": resid, "size": size, "fs": fs, "duration": len(x) / fs}


def _calc(rec: str) -> dict:
    from . import marks
    R = marks.merged_r(rec)
    m = measure(rec, R)
    lost = m["lost"]
    nb = lost.size
    usual = float(np.nanmedian(m["size"])) if np.isfinite(m["size"]).any() else 0.0
    b = np.minimum((R / BIN).astype(np.int64), nb - 1)
    beats = np.bincount(b, minlength=nb)
    # a beat that could not be judged (too few beats around it to know the normal shape) counts as disturbed
    off = ~(m["resid"] <= BEAT_NOISE * usual) if usual > 0 else np.ones(R.size, bool)
    nbad = np.bincount(b[off], minlength=nb)
    why = np.full(nb, "", dtype=object)
    why[(nbad >= 2) & (nbad >= BAD_SHARE * np.maximum(beats, 1))] = "noisy"
    why[beats < MIN_BEATS] = "nobeats"
    why[lost > LOST] = "lost"
    if R.size < 30:                       # no beats marked yet: only missing signal can be told
        why[why != "lost"] = ""
    raw = []
    i = 0
    while i < nb:
        if not why[i]:
            i += 1
            continue
        j = i
        while j + 1 < nb and why[j + 1] == why[i]:
            j += 1
        raw.append([i * BIN, min((j + 1) * BIN, m["duration"]), why[i]])
        i = j + 1
    spans = []
    for s in raw:                         # short clean gaps between two bad stretches are not worth keeping
        if spans and s[0] - spans[-1][1] <= JOIN_S and (s[2] == spans[-1][2] or s[0] == spans[-1][1]):
            if s[2] == spans[-1][2]:
                spans[-1][1] = s[1]
                continue
        spans.append(s)
    secs = {k: 0.0 for k in REASONS}
    for a, b_, k in spans:
        secs[k] += b_ - a
    bad = sum(secs.values())
    inbad = np.zeros(R.size, bool)
    if spans:
        sa, sb = np.array([s[0] for s in spans]), np.array([s[1] for s in spans])
        i = np.searchsorted(sa, R, side="right") - 1
        inbad[i >= 0] = R[i >= 0] < sb[i[i >= 0]]
    return {"bin": BIN, "bad": [[round(a, 3), round(b_, 3), k] for a, b_, k in spans],
            "seconds": {k: round(v, 1) for k, v in secs.items()}, "bad_s": round(bad, 1),
            "pct": round(100.0 * bad / max(m["duration"], 1e-9), 2), "duration": m["duration"],
            "beats": int(R.size), "beats_out": int(inbad.sum()), "judged": bool(R.size >= 30)}


def _path(rec: str):
    return store.rec_dir(rec) / "analysis" / "quality.json"


def get(rec: str, compute: bool = False) -> dict | None:
    """The stored result, or None if it has not been calculated yet (calculated now when compute=True)."""
    hit = _mem.get(rec)
    if hit:
        return hit
    try:
        got = json.loads(_path(rec).read_text())
        if got.get("algo") == ALGO:
            _mem[rec] = dict(got["value"], computed=got["computed"])
            return _mem[rec]
    except (OSError, ValueError, KeyError):
        pass
    if not compute:
        return None
    with _lock:
        if rec in _mem:
            return _mem[rec]
        value, now = _calc(rec), time.time()
        try:
            _path(rec).parent.mkdir(parents=True, exist_ok=True)
            tmp = _path(rec).with_suffix(".tmp")
            tmp.write_text(json.dumps({"algo": ALGO, "computed": now, "value": value}))
            store.swap(tmp, _path(rec))
        except OSError:
            pass
        _mem[rec] = dict(value, computed=now)
        return _mem[rec]


def forget(rec: str) -> None:
    _mem.pop(rec, None)


def stamp(rec: str) -> str:
    """Changes whenever the stored quality result changes: part of the key of results that depend on it."""
    q = get(rec)
    return f"q{q['computed']:.0f}" if q else "q0"


def inside(rec: str, t: np.ndarray) -> np.ndarray:
    """True for each time that falls in a stretch marked as bad (all False if quality was never calculated)."""
    q = get(rec)
    out = np.zeros(np.shape(t), bool)
    if not q or not q["bad"]:
        return out
    a = np.array([s[0] for s in q["bad"]])
    b = np.array([s[1] for s in q["bad"]])
    i = np.searchsorted(a, t, side="right") - 1
    ok = i >= 0
    out[ok] = t[ok] < b[i[ok]]
    return out
