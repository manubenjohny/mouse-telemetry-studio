"""Synthetic mouse telemetry, for development and testing without real data.

Roughly mouse-like: ~570 bpm, PR ~38 ms, QRS ~10 ms, a J wave straight after
the QRS and a small late T wave, plus baseline wander, noise, occasional
dropped beats and premature wide beats. It is NOT a physiological model.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from . import store

HALF = 80  # template half-width in samples at 1 kHz


def _template(fs: float, kind: str) -> np.ndarray:
    t = np.arange(-HALF, HALF + 1) / fs * 1000.0  # ms relative to R

    def g(mu, sd, amp):
        return amp * np.exp(-0.5 * ((t - mu) / sd) ** 2)

    if kind == "normal":
        return (g(-38, 4, 0.10) + g(-3.5, 1.0, -0.08) + g(0, 1.2, 1.0)
                + g(4, 1.5, -0.35) + g(12, 4, 0.16) + g(32, 8, -0.05))
    # premature ventricular-like beat: no P, wide, different axis
    return g(0, 4, 0.9) + g(10, 6, -0.6) + g(30, 10, 0.2)


def beat_times(duration: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Returns (R times in s, is_pvc flags)."""
    n_max = int(duration / 0.07) + 10
    k = np.arange(n_max)
    t_guess = k * 0.105
    rr = (0.105
          + 0.012 * np.sin(2 * np.pi * t_guess / 600.0)      # slow drift
          + 0.003 * np.sin(2 * np.pi * t_guess / 0.35)       # respiratory
          + rng.normal(0, 0.0015, n_max))
    pvc = rng.random(n_max) < 0.002
    pause = rng.random(n_max) < 0.001
    rr[pvc] *= 0.6                      # premature
    rr[np.roll(pvc, 1)] *= 1.4          # compensatory pause
    rr[pause] *= 2.0                    # dropped beat
    t = np.cumsum(rr)
    keep = t < duration - 0.2
    return t[keep], pvc[keep]


def generate(duration: float = 1800.0, fs: float = 1000.0, seed: int = 1,
             name: str | None = None) -> tuple[dict, np.ndarray]:
    """Create a recording in the store. Returns (meta, true R times)."""
    rng = np.random.default_rng(seed)
    r_t, pvc = beat_times(duration, rng)
    r_s = np.round(r_t * fs).astype(np.int64)
    n = int(duration * fs)
    tn, tp = _template(fs, "normal"), _template(fs, "pvc")

    w = store.Writer(
        name or f"Synthetic mouse ECG ({duration / 60:.0f} min)",
        [{"name": "ECG", "unit": "mV", "fs": fs},
         {"name": "Temp", "unit": "degC", "fs": 1.0},
         {"name": "Activity", "unit": "counts", "fs": 1.0}],
    )
    step = 600_000
    for a in range(0, n, step):
        b = min(a + step, n)
        lo, hi = a - HALF, b + HALF
        sel = (r_s >= lo) & (r_s < hi)
        imp_n = np.zeros(hi - lo)
        imp_p = np.zeros(hi - lo)
        idx = r_s[sel] - lo
        amp = 1.0 + rng.normal(0, 0.03, idx.size)
        isp = pvc[sel]
        imp_n[idx[~isp]] = amp[~isp]
        imp_p[idx[isp]] = amp[isp]
        x = fftconvolve(imp_n, tn, mode="same") + fftconvolve(imp_p, tp, mode="same")
        x = x[HALF:HALF + (b - a)]
        tt = np.arange(a, b) / fs
        x += 0.08 * np.sin(2 * np.pi * 2.9 * tt) + 0.05 * np.sin(2 * np.pi * 0.21 * tt + 1.0)
        x += rng.normal(0, 0.015, b - a)
        # occasional movement artifact
        if rng.random() < 0.5:
            c = rng.integers(0, b - a)
            L = int(rng.integers(200, 1500))
            seg = slice(c, min(c + L, b - a))
            x[seg] += rng.normal(0, 0.25, seg.stop - seg.start)
        w.append(0, x)

    ts = np.arange(int(duration))
    act = np.clip(rng.gamma(0.3, 8.0, ts.size) * (np.sin(2 * np.pi * ts / 1200.0) > 0.2), 0, None)
    temp = 36.8 + 0.6 * np.sin(2 * np.pi * ts / 3600.0) + np.cumsum(rng.normal(0, 0.002, ts.size))
    w.append(1, temp)
    w.append(2, act)
    return w.finalize(), r_t
