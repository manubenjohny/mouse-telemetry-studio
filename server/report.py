"""Everything the one-page report of a recording shows, gathered in one answer."""
from __future__ import annotations

import re
import time

import numpy as np

from . import avgbeat, events, jobs, marks, quality, store

BIN = 600.0


def _minutes(s: str, default: int) -> int:
    m = re.match(r"^(\d\d):(\d\d)", s or "")
    return int(m.group(1)) * 60 + int(m.group(2)) if m else default


def dark_mask(start: str | None, on: int, off: int):
    """Function(times in s from the start) -> True where the room lights are off. None if the clock time is unknown."""
    m = re.search(r"(\d\d):(\d\d):(\d\d)", start or "")
    if not m or on == off:
        return None
    s0 = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    length = ((on - off) % 1440) * 60.0
    return lambda t: ((np.asarray(t) + s0 - off * 60.0) % 86400.0) < length


def _slow(rec: str, meta: dict, ecg: int) -> list[dict]:
    out = []
    for i, c in enumerate(meta["channels"]):
        if i == ecg or c["fs"] >= 200:
            continue
        x = np.asarray(store.raw(rec, i, meta), dtype=np.float64)
        per = max(1, int(round(BIN * c["fs"])))
        n = int(np.ceil(x.size / per))
        v = np.full(n * per, np.nan)
        v[:x.size] = x
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mean = np.nanmean(v.reshape(n, per), axis=1)
        out.append({"name": c["name"], "unit": c.get("unit", ""), "bin": per / c["fs"],
                    "v": [None if not np.isfinite(a) else round(float(a), 3) for a in mean]})
    return out


def _heavy(rec: str, on: int, off: int, skip: bool) -> dict:
    meta = store.get_meta(rec)
    dur = meta["duration"]
    sk = rec if skip else None
    T = marks._load_cached(rec)
    m = marks._intervals(T, None, skip=sk)
    out = {"whole": marks._summarise(m)}
    dark = dark_mask(meta.get("start"), on, off)
    if dark is not None:
        d = dark(m["t_R_s"])
        out["dark"] = marks._summarise({k: v[d] for k, v in m.items()})
        out["light"] = marks._summarise({k: v[~d] for k, v in m.items()})
        out["dark_h"] = round(float(dark(np.arange(0, dur, 10.0)).mean() * dur / 3600.0), 2)
    try:
        out["avg"] = avgbeat.average(rec, None, None, None, skip)
        if dark is not None:
            out["avg_dark"] = avgbeat.average(rec, None, None, None, skip, keep=dark)
            out["avg_light"] = avgbeat.average(rec, None, None, None, skip, keep=lambda t: ~dark(t))
            for k in ("avg_dark", "avg_light"):
                out[k].pop("beats", None)
    except ValueError:
        pass
    out["slow"] = _slow(rec, meta, quality.ecg_channel(meta))
    return out


def build(rec: str, on: str = "07:00", off: str = "19:00", skip: bool = True) -> dict:
    meta = store.get_meta(rec)
    on_m, off_m = _minutes(on, 420), _minutes(off, 1140)
    q = quality.get(rec, compute=True)
    with marks.HEAVY:
        heavy = marks.saved(rec, f"report_{on_m}_{off_m}" + ("_clean" if skip else ""),
                            lambda: _heavy(rec, on_m, off_m, skip), algo="3" + marks._qkey(rec, skip).__str__())
        trend = marks.trend_cached(rec, BIN, None, True, meta["duration"], skip)
    ev = events.reviewed(rec)
    lv = ev.get("levels", {}).get("balanced", 70)
    rows: dict = {}
    for e in ev["events"]:
        r = rows.setdefault(e["type"], {"likely": 0, "confirmed": 0, "removed": 0, "added": 0})
        v = e.get("verdict")
        if v == "real":
            r["confirmed"] += 1
        elif v == "reject":
            r["removed"] += 1
        elif v == "added":
            r["added"] += 1
        elif e.get("conf", 50 if not ev.get("checked", True) else 40 if e.get("flag") else 100) >= lv:      # the same rule as the list in the viewer
            r["likely"] += 1
    return {"recording": {k: meta.get(k) for k in ("id", "name", "expt", "mouse", "group", "session", "start", "duration")},
            "lights": {"on": on, "off": off}, "skip": skip, "generated": time.time(),
            "quality": {k: q.get(k) for k in ("pct", "bad_s", "seconds", "bad", "beats", "beats_out", "judged")},
            "work": marks.work_summary([rec]).get(rec, {}), "auto": jobs.last_done(rec),
            "trend": {k: trend.get(k) for k in ("bin", "t", "HR_bpm", "SDNN_ms", "RMSSD_ms", "PR_ms", "QRS_ms", "QT_ms", "QTc_ms", "excluded_pct", "beats")},
            "events": {"rows": rows, "names": ev.get("names", {}), "order": list(events.ORDER), "reviewed": ev.get("reviewed", 0),
                       "checked": ev.get("checked", True), "level": lv},
            **{k: heavy.get(k) for k in ("whole", "light", "dark", "dark_h", "avg", "avg_light", "avg_dark", "slow")}}
