"""Find rhythm events (possible arrhythmias) from the beat-to-beat intervals.

This is a screening tool: it lists places worth looking at, a person decides what they are.
Every RR interval is compared with the median of the 11 intervals around it ("expected").

    pause       RR at least PAUSE x expected (sinus pause, AV block with a dropped beat, sinus exit block)
    early       RR at most EARLY x expected and followed by a longer-than-expected interval
                (premature atrial or ventricular beat)
    fast run    at least RUN_MIN beats in a row each at most RUN x the median of the 101 beats around,
                starting abruptly: the first interval at most ONSET x the median of the 5 before it
                (non-sustained tachycardia; a gradual speeding-up is normal sinus behaviour and is not listed)
    irregular   a stretch where RR keeps changing beat to beat: mean |successive difference| above
                IRREG x mean RR over 20 beats, with no single pause/early beat explaining it
    gap         no beats found for more than GAP_S (signal loss or the detector failed), not an arrhythmia

Each event is then checked against the signal so detection mistakes can be set aside:
    'missed'  a pause with a QRS-sized deflection inside it that has no R mark (the detector skipped a beat)
    'false'   an early beat whose R mark sits on something much smaller than the neighbouring R waves
    'noisy'   the signal around it is much noisier than is typical for this recording
    'burst'   an early beat or fast run that sits in a cluster of large spikes packed closer than BURST_MS
              apart: heart muscle cannot re-activate that fast, so it is movement / muscle / electrode
              artefact. Measured on the lab's recordings this trips on about 1.5% of ordinary beats but on
              most of the timing-only "early beats".
Each early beat and fast run also carries 'checks': the individual findings (spike spacing, QRS shape,
spike size, whether the animal was moving) so a person can see why it was kept or set aside.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter1d

from . import marks, rhythm, store

PAUSE, EARLY, COMP = 1.8, 0.75, 1.10
RUN, RUN_MIN, ONSET = 0.80, 4, 0.80
IRREG, IRREG_N = 0.12, 20
GAP_S = 1.0
BURST_MS, BURST_GAPS, BIG = 30.0, 2, 1.6     # spikes closer than this, at least this many times; 'big' = x normal R
MAX_LIST = 20000
ALGO = 24                 # raise whenever the rules or checks change, so stored results are recalculated
NAMES = {"pause": "Pause / dropped beat", "early": "Early beat", "run": "Fast run", "irregular": "Irregular stretch",
         "gap": "No beats found", "other": "Other", **rhythm.NAMES}
V = rhythm.VTYPES
ORDER = ("altqrs", "vrun", "bigeminy", "couplet", "pvc", "vbeat", "avblock", "pause", "af", "early", "run", "irregular", "gap", "other")
_cache: dict = {}


def _scan(R: np.ndarray) -> list[dict]:
    ev: list[dict] = []
    if R.size < 30:
        return ev
    rr = np.diff(R)
    exp = median_filter(rr, size=11, mode="nearest")
    ratio = rr / exp
    used = np.zeros(rr.size, bool)

    for i in np.flatnonzero(rr > GAP_S):
        ev.append({"t": float(R[i]), "t1": float(R[i + 1]), "type": "gap", "rr": float(rr[i] * 1000), "exp": float(exp[i] * 1000)})
        used[max(0, i - 1):i + 2] = True
    for i in np.flatnonzero((ratio >= PAUSE) & (rr <= GAP_S)):
        ev.append({"t": float(R[i]), "t1": float(R[i + 1]), "type": "pause", "rr": float(rr[i] * 1000), "exp": float(exp[i] * 1000)})
        used[i] = True
    early = np.flatnonzero((ratio[:-1] <= EARLY) & (ratio[1:] >= COMP) & (rr[1:] <= GAP_S))
    for i in early:
        if used[i] or used[i + 1]:
            continue
        ev.append({"t": float(R[i + 1]), "t1": float(R[i + 1]), "type": "early", "rr": float(rr[i] * 1000), "exp": float(exp[i] * 1000)})
        used[i:i + 2] = True

    long_med = median_filter(rr, size=101, mode="nearest")
    fast = rr <= RUN * long_med
    edges = np.flatnonzero(np.diff(np.concatenate([[0], fast.view(np.int8), [0]])))
    for a, b in zip(edges[0::2], edges[1::2]):
        # a real tachycardia starts abruptly; the heart simply speeding up over several beats (sinus) does not count
        abrupt = a >= 3 and rr[a] <= ONSET * np.median(rr[max(0, a - 5):a])
        if b - a >= RUN_MIN and abrupt:
            ev.append({"t": float(R[a]), "t1": float(R[b]), "type": "run", "rr": float(rr[a:b].mean() * 1000),
                       "exp": float(long_med[a] * 1000), "beats": int(b - a)})
            used[a:b] = True

    d = np.abs(np.diff(rr, prepend=rr[0]))
    d[used | np.roll(used, 1)] = 0.0                 # single events should not make a whole stretch "irregular"
    irr = uniform_filter1d(d, IRREG_N) / uniform_filter1d(rr, IRREG_N) > IRREG
    edges = np.flatnonzero(np.diff(np.concatenate([[0], irr.view(np.int8), [0]])))
    for a, b in zip(edges[0::2], edges[1::2]):
        if b - a >= IRREG_N // 2:
            a2, b2 = max(0, a - IRREG_N // 2), min(rr.size - 1, b + IRREG_N // 2)
            ev.append({"t": float(R[a2]), "t1": float(R[b2]), "type": "irregular", "rr": float(rr[a2:b2].mean() * 1000),
                       "exp": float(np.median(exp[a2:b2]) * 1000), "beats": int(b2 - a2)})
    ev.sort(key=lambda e: e["t"])
    return ev


def _check(rec: str, ch: int, ev: list[dict], R: np.ndarray) -> None:
    """Look at the signal around each event and flag likely detection mistakes and noisy stretches."""
    meta = store.get_meta(rec)
    fs = meta["channels"][ch]["fs"]
    x = store.raw(rec, ch, meta)
    sos = signal.butter(2, [30, min(250, fs * 0.45)], "bp", fs=fs, output="sos")
    w = int(0.003 * fs) + 1

    def amp(seg, i):
        return float(np.abs(seg[max(0, i - w):i + w + 1]).max()) if 0 <= i < seg.size else 0.0

    act = next((i for i, c in enumerate(meta["channels"]) if "activ" in c["name"].lower()), None)
    act_x = act_fs = act_typ = act_hi = None
    if act is not None:
        act_x, act_fs = store.raw(rec, act, meta), meta["channels"][act]["fs"]
        sample = np.nan_to_num(np.asarray(act_x[::max(1, len(act_x) // 20000)], dtype=np.float64))
        act_typ, act_hi = float(np.median(sample)), float(np.percentile(sample, 90))
    # this animal's own heart-rate range over the whole recording: a "fast run" that is no faster than
    # its ordinary rate is a slow, uneven rhythm picking back up, not a tachycardia
    rr_all = np.diff(R) * 1000.0
    rr_all = rr_all[(rr_all > 40) & (rr_all < 500)]
    hr_mid, hr_top = (np.percentile(60000.0 / rr_all, [50, 95]) if rr_all.size > 100 else (None, None))
    noise = []
    for e in ev:
        if e["type"] == "gap":
            noise.append(np.nan)
            continue
        a = max(0, int((e["t"] - 1.0) * fs))
        b = min(len(x), int((min(e["t1"], e["t"] + 2.0) + 1.0) * fs))
        seg = signal.sosfiltfilt(sos, np.nan_to_num(np.asarray(x[a:b], dtype=np.float64)))
        k = int(0.02 * fs)
        # noise right at the event: the quietest quarter of 20 ms pieces within 0.2 s of it (between the beats)
        la = max(0, int((e["t"] - 0.2) * fs) - a)
        lb = min(seg.size, int((min(e["t1"], e["t"] + 2.0) + 0.2) * fs) - a)
        loc = seg[la:lb]
        blocks = loc[:loc.size // k * k].reshape(-1, k).std(axis=1)
        nz = float(np.percentile(blocks, 25)) if blocks.size else 0.0
        near = R[(R >= a / fs) & (R <= b / fs)]
        ra = np.array([amp(seg, int(round(t * fs)) - a) for t in near])
        typical = float(np.median(ra)) if ra.size else 0.0
        e["snr"] = round(typical / nz, 1) if nz > 0 else None
        noise.append(nz / typical if typical > 0 else np.nan)
        tmpl = None
        if e["type"] in ("early", "run") + V and near.size >= 6:
            # does the QRS of the event's beats look like the ordinary beats around it? (1 = identical shape)
            idx = np.round(near * fs).astype(np.int64) - a
            q0, q1 = int(0.012 * fs), int(0.018 * fs)
            idx = idx[(idx >= q0) & (idx + q1 <= seg.size)]
            tt = (idx + a) / fs
            mine = (tt >= e["t"] - 1e-3) & (tt <= e["t1"] + 1e-3)
            if mine.any() and (~mine).sum() >= 4:
                tmpl = np.median([seg[i - q0:i + q1] for i in idx[~mine]], axis=0)
                tmpl = tmpl - tmpl.mean()
                cs = []
                for i in idx[mine]:
                    ws = seg[i - q0:i + q1] - seg[i - q0:i + q1].mean()
                    den = np.sqrt((ws * ws).sum() * (tmpl * tmpl).sum())
                    cs.append(float((ws * tmpl).sum() / den) if den > 0 else 0.0)
                e["shape"] = round(float(np.median(cs)), 2)
                # does the normal rhythm march straight through an early beat? Look for a normal-shaped beat
                # exactly where the next ordinary beat was due (one usual interval after the beat before).
                if e["type"] == "early" and e["shape"] < 0.9:
                    n = q0 + q1
                    due = int(round((e["t"] - e["rr"] / 1000.0 + e["exp"] / 1000.0) * fs)) - a
                    tol = int(0.12 * e["exp"] / 1000.0 * fs) + 1
                    best = 0.0
                    for i in range(max(q0, due - tol), min(seg.size - q1, due + tol + 1)):
                        if abs(i - (int(round(e["t"] * fs)) - a)) < 0.015 * fs:
                            continue
                        ws = seg[i - q0:i + q1]
                        if np.ptp(ws) < 0.6 * np.ptp(tmpl):
                            continue
                        ws = ws - ws.mean()
                        den = np.sqrt((ws * ws).sum() * (tmpl * tmpl).sum())
                        best = max(best, float((ws * tmpl).sum() / den) if den > 0 else 0.0)
                    e["through"] = bool(best >= 0.9)
        if e["type"] in ("early", "run") + V and typical > 0:
            checks = []
            if e["type"] in V:
                # a real ventricular beat changes the timing; a normal beat distorted by noise does not
                k0, k1 = np.searchsorted(R, e["t"] - 1e-4), np.searchsorted(R, e["t1"] + 1e-4)
                iv = np.diff(R[max(k0 - 1, 0):min(k1 + 2, R.size)]) * 1000.0
                if iv.size >= 2 and np.all(np.abs(iv - e["exp"]) < 0.10 * e["exp"]):
                    e["through"] = True
                # an extra complex squeezed between two normal beats that keep perfect time is nearly always noise
                if 0 < k0 and k1 < R.size and abs((R[k1] - R[k0 - 1]) * 1000.0 - e["exp"]) < 0.12 * e["exp"]:
                    e["squeezed"] = True
            # 1. spike spacing: large deflections (at least half a normal R), a QRS counted once
            exp_s = e["exp"] / 1000.0
            w0 = max(0, int((e["t"] - 1.3 * exp_s) * fs) - a)
            w1 = min(seg.size, int((min(e["t1"], e["t"] + 2.0) + 1.3 * exp_s) * fs) - a)
            mag = np.abs(seg[w0:w1])
            # for beats judged by shape the bar is lower: a burst of muscle noise a third the size of R is
            # enough to put a false R mark in it or to distort a real beat
            pk, _ = signal.find_peaks(mag, height=(0.3 if e["type"] in V else 0.5) * typical, distance=max(1, int(0.003 * fs)))
            cx_t, cx_a = [], []
            for pidx in pk:
                if cx_t and pidx - cx_t[-1] <= 0.012 * fs:
                    cx_a[-1] = max(cx_a[-1], mag[pidx])
                else:
                    cx_t.append(pidx)
                    cx_a.append(mag[pidx])
            gaps = np.diff(cx_t) * 1000.0 / fs if len(cx_t) > 1 else np.zeros(0)
            n_short = int((gaps < BURST_MS).sum())
            own = "pv" in e or "vg" in e      # found from the signal with its own test for noise (one clean deflection per beat):
            if own:                           # a wide ventricular complex has two large deflections close together, which is not a burst
                pass
            elif n_short >= BURST_GAPS:
                e["flag"] = "burst"
                checks.append([False, f"{len(cx_t)} large spikes, the closest {gaps.min():.0f} ms apart: too fast to be heartbeats"])
            else:
                checks.append([True, "No cluster of spikes packed too closely to be heartbeats"])
            # 2. QRS shape compared with the ordinary beats around it
            if "shape" in e:
                checks.append([e["shape"] >= 0.75 or own, "QRS has the same shape as the normal beats" if e["shape"] >= 0.9
                               else "QRS shape slightly different from the normal beats" if e["shape"] >= 0.75
                               else ("QRS shape different from the normal beats" if own else "QRS shape different from the normal beats (ventricular beat, or artefact)")])
            # 3. spike size
            big = float(max(cx_a) / typical) if cx_a else 0.0
            if big > BIG and not own:
                checks.append([False, f"Largest spike is {big:.1f} times a normal R wave"])
            # 4. was the animal moving?
            if act_x is not None:
                i0 = max(0, int((e["t"] - 2) * act_fs))
                av = float(np.nan_to_num(np.asarray(act_x[i0:i0 + max(1, int(5 * act_fs))], dtype=np.float64)).mean())
                moving = av > act_hi
                if e["type"] in V:       # movement is not evidence against these: CPVT arrhythmias come with exertion
                    checks.append([True, f"Animal {'active' if moving else 'not moving much'} (activity {av:.0f}; typical {act_typ:.0f}, busy above {act_hi:.0f})"
                                   + ("; exertion is when CPVT arrhythmias appear" if moving else "")])
                    e["active"] = bool(moving)
                else:
                    checks.append([not moving, f"Animal {'moving' if moving else 'not moving much'} (activity {av:.0f}; typical {act_typ:.0f}, busy above {act_hi:.0f})"])
            if e["type"] == "run" and hr_mid is not None:
                bpm = 60000.0 / e["rr"]
                e["rate"] = "usual" if bpm <= hr_mid else "high" if bpm <= hr_top else "above"
                checks.append([bool(bpm > hr_top), f"{bpm:.0f} bpm is " + (
                    f"no faster than this animal's ordinary heart rate (median {hr_mid:.0f} bpm): a slow rhythm picking back up, not a tachycardia" if bpm <= hr_mid
                    else f"within this animal's normal range (median {hr_mid:.0f}, top 5% above {hr_top:.0f} bpm)" if bpm <= hr_top
                    else f"faster than this animal's heart rate 95% of the time (above {hr_top:.0f} bpm)")])
            if e["type"] == "pvc":
                p = e["pv"]
                e["prem"] = True
                checks.append([True, f"QRS is wide: {p['width']:.0f} ms against {p['width_n']:.0f} ms for the normal beats around it (a beat that starts in the ventricle spreads slowly)"
                               + ("; its main deflection points the other way" if p["flip"] else "")])
                e["prem"] = not p.get("ontime")
                checks.append([False, f"Not early ({e['rr']:.0f} ms after the beat before, {e['exp']:.0f} expected): but the next beat comes late after it ({p['next_ms']:.0f} ms), and it is wide with the shape of this animal's early ventricular beats: the same focus firing late"] if p.get("ontime")
                              else [True, f"Comes early ({e['rr']:.0f} ms after the beat before, {e['exp']:.0f} expected) and the next beat comes late ({p['next_ms']:.0f} ms): the pause a ventricular beat leaves"])
                checks.append([p["swings"] <= rhythm.PVC_SWINGS, "The beats either side of it are normal, and it is one clean deflection, not a burst of fast swings" if p["swings"] <= rhythm.PVC_SWINGS
                               else "The beats either side of it are normal, but the signal around it is not quite clean (some fast swings): could be noise"])
                checks.append([p["family"] >= rhythm.FAMILY_MIN, f"Same shape as {p['family'] - 1} other early wide beats in this recording: one ventricular focus firing repeatedly" if p["family"] >= rhythm.FAMILY_MIN
                               else "Its shape is seen only here in this recording: a one-off, less certain than a shape that recurs" if p["family"] == 1
                               else "Its shape is seen only twice in this recording: less certain than a shape that recurs often"])
            g = e.get("vg")
            if e["type"] == "couplet" and g:
                checks.append([True, f"Two beats in a row, both wide ({g['width']:.0f} ms against {g['width_n']:.0f} ms for the normal beats around them) and unlike the normal QRS"
                               + ("; the main deflection points the other way" if g["flip"] else "")])
                checks.append([True, f"The first comes early ({g['first_ms']:.0f} ms after the beat before, {e['exp']:.0f} expected), the second {e['rr']:.0f} ms later, and the next normal beat comes late ({g['post_ms']:.0f} ms): the pause ventricular beats leave"] if g["early"] <= rhythm.PVC_EARLY
                              else [False, f"The first is not early ({g['first_ms']:.0f} ms after the beat before, {e['exp']:.0f} expected), but the second follows {e['rr']:.0f} ms later and the next normal beat comes late ({g['post_ms']:.0f} ms)"])
                checks.append([True, "Normal beats either side, each beat one clean deflection, and the normal rhythm does not carry on through them"])
            if e["type"] == "vrun" and g:
                checks.append([True, f"{e['beats']} beats in a row, every one wide ({g['width']:.0f} ms against {g['width_n']:.0f} ms normal) and unlike the normal QRS"
                               + ("; the main deflection points the other way" if g["flip"] else "")])
                checks.append([True, f"Faster than the normal beats just before it: {e['rr']:.0f} ms between its beats ({60000 / e['rr']:.0f} per minute) against {e['exp']:.0f} ms"])
                checks.append([g["early"] <= rhythm.PVC_EARLY, f"Starts with an early beat ({g['first_ms']:.0f} ms after the beat before)" if g["early"] <= rhythm.PVC_EARLY
                               else f"Its first beat is not early ({g['first_ms']:.0f} ms after the beat before, {e['exp']:.0f} expected): the run speeds up after it starts"])
                checks.append([g["post"] >= rhythm.PVC_PAUSE, f"A pause follows it ({g['post_ms']:.0f} ms to the next normal beat)" if g["post"] >= rhythm.PVC_PAUSE
                               else f"No pause after it ({g['post_ms']:.0f} ms to the next normal beat)"])
                checks.append([True, "Normal beats either side, each beat one clean deflection, not a burst of fast swings"])
            if e["type"] == "bigeminy":
                checks.append([True, f"{e['beats']} ventricular beats (PVCs) in a row with exactly one normal beat between each: every second beat is a PVC"])
                checks.append([True, f"Each one is wide ({g['width']:.0f} ms against {g['width_n']:.0f} ms normal), early ({e['rr']:.0f} ms after the normal beat before it, {e['exp']:.0f} expected) and followed by a pause"] if g
                              else [True, "Each one is wide, early and followed by a pause"])
            if e["type"] == "vbeat":
                e["prem"] = bool(e["rr"] < 0.9 * e["exp"])
                checks.append([False, (f"{e['beats']} odd-shaped beats in a row, but not a clear couplet or run: they are not all wide, clean and off the timing of the normal rhythm" if e.get("beats", 1) > 1
                                       else "Odd-shaped, but not a clear premature ventricular beat: it is not both wide, early and followed by a pause with normal beats either side")])
                checks.append([e["prem"], f"Comes early ({e['rr']:.0f} ms after the beat before, {e['exp']:.0f} expected)" if e["prem"]
                               else f"Not early ({e['rr']:.0f} ms after the beat before, {e['exp']:.0f} expected): ventricular ectopic beats normally come early"])
            if e.get("squeezed"):
                checks.append([False, "Squeezed between two normal beats that keep perfect time: almost always a noise spike marked as a beat"])
            if e["type"] == "pvc" and e.get("through"):
                pass                               # said above, in the PVC's own words
            elif e["type"] in V:
                checks.append([not e.get("through", False), "Beat timing is completely unchanged: more likely normal beats distorted by noise than ventricular beats"
                               if e.get("through") else "Beat timing is disturbed, as ventricular beats would do"])
            elif "through" in e:
                checks.append([not e["through"], "A normal beat still arrives exactly on time: the rhythm carries on straight through this (usual for artefact; a real beat squeezed between two normal ones is rare)"
                               if e["through"] else "The normal rhythm is disturbed by it, as a real early beat would do"])
            e["checks"] = checks
        if e["type"] == "pause" and typical > 0:
            i0, i1 = int(round(e["t"] * fs)) - a + int(0.02 * fs), int(round(e["t1"] * fs)) - a - int(0.02 * fs)
            if i1 > i0:
                inside = np.abs(seg[i0:i1]).max()
                if inside >= 0.5 * typical:
                    e["flag"] = "missed"
                elif inside >= 0.25 * typical:      # a real pause is quiet between its two beats
                    e["flag"] = "noisy"
        if e["type"] == "early" and typical > 0:
            if e["rr"] < 35.0 or amp(seg, int(round(e["t"] * fs)) - a) < 0.5 * typical:
                e["flag"] = "false"
    nz = np.array(noise)
    ok = np.isfinite(nz)
    if ok.sum() >= 10:
        limit = max(0.12, 2.5 * float(np.median(nz[ok])))    # between-beat noise relative to R height
    else:
        limit = 0.12
    for e, v in zip(ev, nz):
        if "flag" not in e and np.isfinite(v) and v > limit and e["type"] != "altqrs":
            e["flag"] = "noisy"


def _confidence(e: dict) -> int:
    """0-100: how well an event survives the checks. It is evidence weighed up, not a probability.
    The app's sensitivity setting lists events at or above STRICT / BALANCED, or everything."""
    c = 100
    if "flag" in e:
        c -= 60                                   # artefact burst, false or missed R mark, noisy signal
    fails = " ".join(t for ok, t in e.get("checks", ()) if not ok)
    moving, odd = "Animal moving" in fails, e.get("shape", 1.0) < 0.75
    if e["type"] in V:
        moving = False
    if moving:
        c -= 15
    if moving and odd:
        c -= 20                                   # an odd-shaped complex while moving is usually movement
    if e["type"] == "vbeat":
        c -= 35 if e.get("prem") else 45          # odd-shaped only: never in the strict or balanced list
    if e["type"] == "pvc" and e.get("pv", {}).get("family", 9) < rhythm.FAMILY_MIN:
        c -= 20                                   # a shape that does not recur: balanced list, not strict
    if e["type"] == "pvc" and e.get("pv", {}).get("ontime"):
        c -= 15 - (25 if e.get("through") else 0)  # by shape, not timing: balanced list (the generic "timing unchanged" penalty is not added on top)
    if e["type"] == "pvc" and e.get("pv", {}).get("swings", 0) > rhythm.PVC_SWINGS:
        c -= 15                                   # not quite one clean deflection
    if e.get("squeezed"):
        c -= 35
    if e["type"] == "af" and e.get("p_weak"):
        c -= 25
    if e["type"] == "af" and e.get("p_same"):
        c -= 30
    if e["type"] == "avblock":
        c -= (0 if e.get("ontime") else 15) + (0 if e.get("pcorr", 1) >= 0.85 else 10)
    g = e.get("vg") or {}
    if e["type"] == "vrun" and e.get("beats", 0) <= 3 and (e.get("form") == "polymorphic" or g.get("early", 0) > rhythm.PVC_EARLY):
        c -= 25                                   # three beats, unlike each other or not starting early: balanced list at most
    if e["type"] == "couplet" and g.get("early", 0) > rhythm.PVC_EARLY:
        c -= 20                                   # judged by the pause after it only
    if "Largest spike" in fails:
        c -= 15
    if e.get("through"):
        c -= 25
    c -= {"usual": 40, "high": 15}.get(e.get("rate"), 0)
    if e.get("snr") is not None and e["snr"] < 8:
        c -= 10
    return max(0, c)


STRICT, BALANCED = 90, 70


def find(rec: str, sources=None, ch: int | None = None) -> dict:
    with marks.HEAVY:
        return _find(rec, sources, ch)


def _find(rec: str, sources=None, ch: int | None = None) -> dict:
    key = (rec, marks.revision(rec), tuple(sources or marks.SOURCES))
    if _cache.get("key") == key:
        return _cache["val"]
    val = marks.saved(rec, "rhythm_events_" + "+".join(sources or marks.SOURCES), lambda: _calc(rec, sources, ch), algo=ALGO)
    _cache["key"], _cache["val"] = key, val
    return val


def _calc(rec: str, sources=None, ch: int | None = None) -> dict:
    meta = store.get_meta(rec)
    if ch is None:
        ch = next((i for i, c in enumerate(meta["channels"]) if "ecg" in c["name"].lower() or "ekg" in c["name"].lower()), 0)
    R = marks._merge_r(marks._load_cached(rec, True), sources)
    ev = _scan(R)
    sh = None
    if R.size >= 30:
        # beats judged by QRS shape: ventricular beats, couplets, bigeminy, runs
        sh = rhythm.beat_shapes(rec, ch, R)
        early = np.array([e["t"] for e in ev if e["type"] == "early"])
        exp_s = median_filter(np.diff(R), size=11, mode="nearest")
        vs = rhythm.ventricular(R, sh, exp_s)
        # ventricular beats, couplets, bigeminy and runs come from the signal itself (every complex, not only
        # the marked beats). Odd-shaped marked beats that are none of them stay "odd-shaped beats".
        pv = [dict(v) for v in rhythm.pvcs_saved(rec, ch)]
        vg = [dict(v) for v in rhythm.vgroups_saved(rec, ch)]
        gone = np.array([t for g in vg for t in g.get("members", ())])           # PVCs that make up a bigeminy
        pv = [v for v in pv if not (gone.size and float(np.abs(gone - v["t"]).min()) < 0.015)]
        pt = np.array([v["t"] for v in pv])
        g0, g1 = np.array([g["t"] for g in vg]) - 0.015, np.array([g["t1"] for g in vg]) + 0.015
        def hit(t0, t1=None):                     # a PVC within it, or inside a couplet / bigeminy / run
            t1 = t0 if t1 is None else t1
            return bool(pt.size and ((pt >= t0 - 0.015) & (pt <= t1 + 0.015)).any()) or bool(g0.size and ((g0 <= t1) & (g1 >= t0)).any())
        ev = [e for e in ev if not (e["type"] == "early" and hit(e["t"]))]      # listed once, as the ventricular event
        for v in vs:
            if hit(v["t"], v["t1"]) or (v["beats"] == 1 and early.size and float(np.abs(early - v["t"]).min()) < 0.005):
                continue                          # the same thing, or already listed as an early beat (its shape is reported there)
            ev.append(v)
        ev += pv + vg
        # stretches where the QRS changes on every beat, found from the signal itself. What the beat-by-beat
        # search listed inside such a stretch (single PVCs, couplets, "irregular", ...) is the same thing seen
        # piecemeal, so it is folded into the stretch.
        alts = [dict(a) for a in rhythm.alternating_saved(rec, ch)]
        if alts:
            a0 = np.array([a["t"] for a in alts]) - 0.05
            a1 = np.array([a["t1"] for a in alts]) + 0.05
            keep = []
            for e in ev:
                j = int(np.searchsorted(a0, e["t"], side="right")) - 1
                if e["type"] != "gap" and j >= 0 and e["t1"] <= a1[j]:
                    alts[j]["folded"] = alts[j].get("folded", 0) + 1
                else:
                    keep.append(e)
            ev = keep + alts
        ev.sort(key=lambda e: e["t"])
        rhythm.forget_complexes()
    total = len(ev)
    counts: dict = {}
    left_out: dict = {}
    if total > MAX_LIST:
        # too many to check one by one: timing-only findings are left out first (latest in the recording first),
        # so that what was read from the signal itself is always checked and scored
        for typ in ("early", "irregular", "vbeat", "run"):
            over = len(ev) - MAX_LIST
            if over <= 0:
                break
            idx = [i for i, e in enumerate(ev) if e["type"] == typ][-over:]
            left_out[typ] = len(idx)
            drop = set(idx)
            ev = [e for i, e in enumerate(ev) if i not in drop]
        total = len(ev)
    if total <= MAX_LIST:
        _check(rec, ch, ev, R)
        for e in ev:
            if e["type"] == "vrun":
                if "form" in e:
                    e.setdefault("checks", []).append([True, {
                        "bidirectional": "QRS alternates between two shapes beat to beat: bidirectional pattern, typical of CPVT",
                        "polymorphic": "QRS shape keeps changing through the run: polymorphic",
                        "monomorphic": "Every beat of the run has the same shape: monomorphic"}[e["form"]]])
            elif e["type"] == "pause" and "flag" not in e:
                rhythm.av_block(rec, ch, e, R)
            elif e["type"] == "irregular" and "flag" not in e:
                rhythm.afib(rec, ch, e, R, sh)
        for e in ev:
            if e["type"] == "altqrs":
                e["checks"] = [list(c) for c in e["checks"]] + ([[True, f"{e['folded']} separate findings inside it (single beats, couplets, irregular stretches) were folded into this one"]] if e.get("folded") else [])
                e["conf"] = max(0, e["conf"] - (60 if "flag" in e else 0))
                continue
            e["conf"] = _confidence(e)
    for e in ev:
        c = counts.setdefault(e["type"], {"all": 0, "clean": 0})
        c["all"] += 1
        c["clean"] += "flag" not in e
        e["t"], e["t1"], e["rr"], e["exp"] = round(e["t"], 4), round(e["t1"], 4), round(e["rr"], 1), round(e["exp"], 1)
    val = {"beats": int(R.size), "counts": counts, "total": total, "checked": total <= MAX_LIST, "left_out": left_out,
           "events": ev[:MAX_LIST], "names": NAMES,
           "levels": {"strict": STRICT, "balanced": BALANCED}, "rules": {"pause": PAUSE, "early": EARLY, "run": RUN, "run_min": RUN_MIN, "irregular": IRREG, "gap_s": GAP_S}}
    return val


# ---- a person's verdicts: confirm or remove a found event, or add one the detector did not list ----

VERDICTS = ("real", "reject", "added")
MATCH_S = 0.05


# A person's verdicts are kept in the recording's own folder: <data>/<recording>/verdicts.json
_vlock = __import__("threading").RLock()
_vmem: dict = {}


def _vfile(rec: str):
    return store.rec_dir(rec) / "verdicts.json"


def labels(rec: str) -> list[dict]:
    import json
    with _vlock:
        if rec in _vmem:
            return list(_vmem[rec])
        try:
            rows = json.loads(_vfile(rec).read_text())
        except (OSError, ValueError):
            rows = []
            con = marks.legacy_db()            # verdicts given with an earlier version: carried over once
            if con is not None:
                try:
                    rows = [{"t": r[0], "t1": r[1], "type": r[2], "verdict": r[3], "note": r[4], "created": r[5]} for r in con.execute(
                        "SELECT t,t1,type,verdict,note,created FROM event_labels WHERE rec=? ORDER BY t", (rec,))]
                except Exception:  # noqa: BLE001
                    rows = []
                finally:
                    con.close()
            if store.rec_dir(rec).is_dir():
                _vwrite(rec, rows)
        _vmem[rec] = rows
        return list(rows)


def _vwrite(rec: str, rows: list[dict]) -> None:
    import json
    tmp = _vfile(rec).with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    store.swap(tmp, _vfile(rec))
def count_labels(rec: str) -> int:
    return len(labels(rec))


def forget(rec: str | None = None) -> None:
    with _vlock:
        _vmem.clear() if rec is None else _vmem.pop(rec, None)
    if rec is None or _cache.get("key", (None,))[0] == rec:
        _cache.clear()


def set_label(rec: str, t: float, t1: float, typ: str, verdict: str | None, note: str = "") -> dict:
    """verdict None clears the verdict (or deletes an added event)."""
    import time
    if typ not in NAMES:
        raise ValueError("Unknown event type")
    if verdict is not None and verdict not in VERDICTS:
        raise ValueError("Unknown verdict")
    with _vlock:
        rows = [r for r in labels(rec) if not (r["type"] == typ and abs(r["t"] - t) <= MATCH_S)]
        if verdict is not None:
            rows.append({"t": float(t), "t1": float(max(t, t1)), "type": typ, "verdict": verdict, "note": note[:200], "created": time.time()})
            rows.sort(key=lambda r: r["t"])
        _vwrite(rec, rows)
        _vmem[rec] = rows
    return {"ok": True}


def reviewed(rec: str, sources=None) -> dict:
    """The found events with each person's verdict attached, plus the events added by hand."""
    base = find(rec, sources)
    lab = labels(rec)
    by_type: dict = {}
    for lb in lab:
        if lb["verdict"] != "added":
            by_type.setdefault(lb["type"], []).append(lb)
    ev = []
    for e in base["events"]:
        hit = next((lb for lb in by_type.get(e["type"], ()) if abs(lb["t"] - e["t"]) <= MATCH_S), None)
        ev.append(dict(e, verdict=hit["verdict"]) if hit else e)
    for lb in lab:
        if lb["verdict"] == "added":
            ev.append({"t": round(lb["t"], 4), "t1": round(lb["t1"], 4), "type": lb["type"], "verdict": "added",
                       "rr": 0.0, "exp": 0.0, "note": lb["note"]})
    ev.sort(key=lambda e: e["t"])
    return dict(base, events=ev, reviewed=sum(1 for e in ev if e.get("verdict")))


def csv(rec: str, sources=None) -> str:
    q = lambda x: '"' + str(x).replace('"', '""') + '"'
    lines = ["start_s,end_s,type,your_verdict,confidence,automatic_check,interval_ms,expected_ms,beats,note"]
    for e in reviewed(rec, sources)["events"]:
        lines.append(",".join([f"{e['t']:.3f}", f"{e['t1']:.3f}", q(NAMES[e["type"]]), e.get("verdict", ""), str(e.get("conf", "")), e.get("flag", ""),
                               f"{e['rr']:.1f}" if e["rr"] else "", f"{e['exp']:.1f}" if e["exp"] else "",
                               str(e.get("beats", "")), q(e.get("note", ""))]))
    return "\n".join(lines) + "\n"
