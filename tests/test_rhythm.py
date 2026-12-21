"""Planted-event test for server/rhythm.py: takes a quiet stretch of a real recording, plants known
arrhythmias in a copy held in memory (the stored recording is not touched) and checks they are found.

    python -m tests.test_rhythm <recording id>
"""
import sys

import numpy as np
from scipy.ndimage import median_filter

from server import marks, rhythm, store


def main(rec: str) -> None:
    meta = store.get_meta(rec)
    fs = meta["channels"][0]["fs"]
    R_all = marks._merge_r(marks._load_cached(rec, True))
    rr = np.diff(R_all)
    # a steady, quiet 60 s stretch
    best = None
    for k in range(2000, R_all.size - 2000, 500):
        w = rr[k:k + 500]
        if w.max() < 0.25 and w.std() / w.mean() < 0.05:
            best = k
            break
    assert best is not None, "no steady stretch found"
    t0 = R_all[best] - 1.0
    real = store.raw(rec, 0, meta)
    a = int(t0 * fs)
    x = np.array(real[a:a + int(70 * fs)], dtype=np.float32)
    R = R_all[(R_all > t0 + 0.5) & (R_all < t0 + 69)] - a / fs
    ri = np.round(R * fs).astype(int)
    orig_raw, orig_meta = store.raw, store.get_meta
    m2 = dict(meta, channels=[dict(meta["channels"][0], n=x.size)])
    store.get_meta = lambda r, _m=m2: _m
    ok = True

    def use(arr):
        store.raw = lambda r, ch, meta=None, _a=arr: _a

    def erase(arr, i, before, after):       # replace a piece of a beat with a straight line
        p, q = i - int(before * fs), i + int(after * fs)
        arr[p:q] = np.linspace(arr[p], arr[q], q - p)

    try:
        # 1. AV block: remove one QRS-T, keep its P wave
        k = 100
        y = x.copy()
        erase(y, ri[k], 0.012, 0.070)
        use(y)
        Rb = np.delete(R, k)
        e = {"t": float(Rb[k - 1]), "t1": float(Rb[k]), "type": "pause", "rr": (Rb[k] - Rb[k - 1]) * 1000, "exp": float(np.median(np.diff(R)) * 1000)}
        rhythm.av_block(rec, 0, e, Rb)
        print("planted AV block      ->", e["type"], e.get("p"), e.get("block"), "P match", e.get("pcorr"), [c[1][:90] for c in e.get("checks", [])])
        ok &= e["type"] == "avblock" or e.get("p") == "unclear"      # "cannot tell" is acceptable, "no P wave" is not
        # 2. sinus pause: remove the P wave as well
        y = x.copy()
        erase(y, ri[k], 0.075, 0.070)
        use(y)
        e = {"t": float(Rb[k - 1]), "t1": float(Rb[k]), "type": "pause", "rr": (Rb[k] - Rb[k - 1]) * 1000, "exp": float(np.median(np.diff(R)) * 1000)}
        rhythm.av_block(rec, 0, e, Rb)
        print("planted sinus pause   ->", e["type"], e.get("p"))
        ok &= e["type"] == "pause" and e.get("p") in ("none", "unclear")
        # 3. bidirectional ventricular tachycardia: 10 wide complexes of alternating direction, 60 ms apart
        y = x.copy()
        i0, i1 = ri[200] - int(0.03 * fs), ri[207] + int(0.08 * fs)
        y[i0:i1] = np.linspace(y[i0], y[i1], i1 - i0)
        amp = float(np.ptp(x[ri[50] - 12:ri[50] + 20]))
        tt = np.arange(-int(0.015 * fs), int(0.025 * fs)) / fs
        shape = np.exp(-(tt / 0.006) ** 2) - 0.6 * np.exp(-((tt - 0.012) / 0.008) ** 2)
        vt = []
        for j in range(10):
            c = i0 + int((0.03 + 0.06 * j) * fs)
            if c + 30 >= i1:
                break
            y[c - int(0.015 * fs):c + int(0.025 * fs)] += (1 if j % 2 == 0 else -1) * 0.8 * amp * shape
            vt.append(c / fs)
        use(y)
        Rv = np.sort(np.concatenate([R[:200], vt, R[208:]]))
        sh = rhythm.beat_shapes(rec, 0, Rv)
        ev = rhythm.ventricular(Rv, sh, median_filter(np.diff(Rv), size=11, mode="nearest"))
        runs = [v for v in ev if v["type"] == "vrun"]
        for v in runs:
            rhythm.describe_run(rec, 0, v, Rv)
        print("planted bidirectional VT ->", [(v["beats"], v.get("form"), round(60000 / v["rr"])) for v in runs], "| other odd events:", len(ev) - len(runs))
        ok &= any(v.get("form") == "bidirectional" and v["beats"] >= len(vt) - 2 for v in runs)
        # 4. atrial fibrillation: beats moved to random intervals with their P waves erased
        y = np.full(x.size, np.float32(np.median(x)))
        rng = np.random.default_rng(1)
        t, Ra, src = 1.0, [], 20
        mean = float(np.median(np.diff(R)))
        while t < 60 and src < ri.size - 2:
            i, c = ri[src], int(t * fs)
            beat = x[i - int(0.012 * fs):i + int(0.06 * fs)] - x[i - int(0.012 * fs)]
            y[c - int(0.012 * fs):c - int(0.012 * fs) + beat.size] += beat
            Ra.append(c / fs)
            t += mean * rng.uniform(0.7, 1.4)
            src += 1
        y += rng.normal(0, 0.004, y.size).astype(np.float32)
        Ra = np.array(Ra)
        # steady beats with P waves are needed nearby for the comparison: put the real signal after it
        y2 = np.concatenate([y[:int(31 * fs)], x[int(31 * fs):]])
        Rm = np.concatenate([Ra[Ra < 30.5], R[R > 31.5]])
        use(y2)
        sh = rhythm.beat_shapes(rec, 0, Rm)
        e = {"t": float(Rm[20]), "t1": float(Rm[70]), "type": "irregular", "beats": 50}
        rhythm.afib(rec, 0, e, Rm, sh)
        print("planted fibrillation  ->", e["type"], "turning-point ratio", e.get("tpr"), "P left", e.get("p_ratio"), [c[1][:90] for c in e.get("checks", [])])
        ok &= e["type"] == "af"
        # 5. control: an untouched steady stretch must not be called fibrillation or block
        use(x)
        sh = rhythm.beat_shapes(rec, 0, R)
        e = {"t": float(R[300]), "t1": float(R[350]), "type": "irregular", "beats": 50}
        rhythm.afib(rec, 0, e, R, sh)
        ev = rhythm.ventricular(R, sh, median_filter(np.diff(R), size=11, mode="nearest"))
        print("untouched stretch     ->", e["type"], "| odd-shaped events:", len(ev))
        ok &= e["type"] == "irregular" and len(ev) <= 3
    finally:
        store.raw, store.get_meta = orig_raw, orig_meta
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1])
