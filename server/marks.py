"""Annotation marks (one folder of arrays per recording) and the interval measurements derived from them.

A mark is a labelled instant in a recording. Labels:
    Pon  P-wave onset        P    P-wave peak
    Q    QRS onset           R    R peak
    S    S nadir             J    QRS end (J point)
    Jw   J-wave peak         T    T-wave peak
    Toff T-wave end
source is 'manual' (a person placed it), 'auto' (one of our algorithms did)
or 'ponemah' (imported from Ponemah's own analysis).
Every mark keeps its source so training data can always be told apart
from predictions. Where several sources mark the same thing on a beat,
the higher-priority source wins: manual, then auto, then ponemah.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager

import numpy as np

from . import store

SOURCES = ("manual", "auto", "ponemah")   # in priority order
LABELS = ["Pon", "P", "Q", "R", "S", "J", "Jw", "T", "Toff"]
PRE = ["Pon", "P", "Q"]                 # belong to the next R
POST = ["S", "J", "Jw", "T", "Toff"]    # belong to the previous R
MAX_PRE, MAX_POST = 0.15, 0.20          # seconds from R
SAME_BEAT = 0.015                       # two R marks closer than this are one beat


_mem: dict = {}                           # finished results already read from disk this run
HEAVY = __import__("threading").RLock()   # one whole-recording calculation at a time; the others then reuse its result


def saved(rec: str, name: str, fn, algo: int = 1) -> dict:
    """Result of fn() for this recording, stored as a file beside the recording and reused until its marks change.

    Files live in data/<recording>/analysis/<name>.json. Each remembers the marks revision it was
    calculated from; 'algo' is raised when the calculation itself is changed, which also retires old files.
    The returned dict carries 'computed': when the calculation was actually done.
    """
    import json
    import re as _re
    d = store.rec_dir(rec) / "analysis"
    path = d / (_re.sub(r"[^A-Za-z0-9._+-]+", "_", name) + ".json")
    rev = revision(rec)
    try:
        got = json.loads(path.read_text())
        if got.get("rev") == rev and got.get("algo") == algo:
            return dict(got["value"], computed=got["computed"], from_file=True)
    except (OSError, ValueError, KeyError):
        pass
    value = fn()
    now = time.time()
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rev": rev, "algo": algo, "computed": now, "value": value}))
        store.swap(tmp, path)
    except OSError:
        pass                                  # could not store it; the result is still returned
    return dict(value, computed=now, from_file=False)


def parse_sources(s: str | None) -> tuple[str, ...]:
    if not s:
        return SOURCES
    got = tuple(x for x in SOURCES if x in s.split(","))
    return got or SOURCES


# ---- storage: one small folder of arrays per recording ----
#
#   <data>/<recording>/marks/<label>_<source>.npy   the times of those marks, in seconds, sorted
#   <data>/<recording>/marks/index.json             how many of each, and the revision (raised on every change)
#
# A recording's marks are read into memory when it is first used (a few of them are kept there) and
# every question is then answered from those sorted arrays. A change rewrites only the arrays it touched.
# Earlier versions kept all marks of all recordings in one database (marks.db); a recording found
# without a marks folder is converted from that database the first time it is used.

FORMAT = 1
KEEP_OPEN = 4
_stores: "dict[str, _Store]" = {}
_open_lock = threading.RLock()
_idx_cache: dict = {}


class _Store:
    def __init__(self, rec: str):
        self.rec = rec
        self.dir = store.rec_dir(rec) / "marks"
        self.arr: dict = {(lb, s): np.zeros(0) for lb in LABELS for s in SOURCES}
        self.rev = 0
        self.dirty: set = set()
        self.depth = 0
        self.changed = False
        self.lock = threading.RLock()

    def counts(self) -> dict:
        return {f"{lb}_{s}": int(a.size) for (lb, s), a in self.arr.items()}

    def flush(self) -> None:
        if not self.changed:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        for lb, s in self.dirty:
            tmp = self.dir / f"{lb}_{s}.tmp.npy"
            np.save(tmp, self.arr[(lb, s)])
            store.swap(tmp, self.dir / f"{lb}_{s}.npy")
        self.dirty.clear()
        idx = {"format": FORMAT, "rev": self.rev, "counts": self.counts(), "saved": time.time()}
        tmp = self.dir / "index.tmp"
        tmp.write_text(json.dumps(idx))
        store.swap(tmp, self.dir / "index.json")
        _idx_cache[self.rec] = idx
        self.changed = False

    def set(self, key, a: np.ndarray) -> None:
        self.arr[key] = a
        self.dirty.add(key)
        self.touch()

    def touch(self) -> None:
        if not self.changed:
            self.rev += 1
            self.changed = True


def legacy_db():
    """The single database earlier versions used, opened read-only, or None if it is not there."""
    p = store.DATA_DIR / "marks.db"
    if not p.exists():
        return None
    try:
        return sqlite3.connect("file:" + p.as_posix().replace("?", "%3f").replace("#", "%23") + "?mode=ro", uri=True, timeout=60)
    except sqlite3.Error:
        return None


def _from_legacy(st: _Store) -> bool:
    con = legacy_db()
    if con is None:
        return False
    try:
        for lb in LABELS:
            for s in SOURCES:
                rows = con.execute("SELECT t FROM marks WHERE rec=? AND label=? AND source=? ORDER BY t", (st.rec, lb, s)).fetchall()
                st.arr[(lb, s)] = np.unique(np.fromiter((r[0] for r in rows), dtype=np.float64, count=len(rows)))
        r = con.execute("SELECT rev FROM revs WHERE rec=?", (st.rec,)).fetchone()
        st.rev = r[0] if r else 0
    except sqlite3.Error:
        return False
    finally:
        con.close()
    return True


def converted(rec: str) -> bool:
    return (store.rec_dir(rec) / "marks" / "index.json").exists()


def _open(rec: str) -> _Store:
    st = _stores.get(rec)
    if st is not None:
        return st
    with _open_lock:
        st = _stores.get(rec)
        if st is not None:
            return st
        if not store.rec_dir(rec).is_dir():
            raise KeyError(rec)
        st = _Store(rec)
        try:
            idx = json.loads((st.dir / "index.json").read_text())
            st.rev = int(idx.get("rev", 0))
            for key in st.arr:
                f = st.dir / f"{key[0]}_{key[1]}.npy"
                if f.exists():
                    st.arr[key] = np.load(f)
        except (OSError, ValueError):
            if _from_legacy(st):                 # first use since the change of format: keep it in the new one
                st.dirty = set(st.arr)
            st.changed = True
            st.flush()
        idle = [k for k, v in _stores.items() if v.depth == 0]
        while len(_stores) >= KEEP_OPEN and idle:
            _stores.pop(idle.pop(0))
        _stores[rec] = st
        return st


def forget(rec: str | None = None) -> None:
    """Drop what is held in memory (after a recording was removed, or the data folder changed)."""
    with _open_lock:
        if rec is None:
            _stores.clear()
            _idx_cache.clear()
            _mem.clear()
            _work.clear()
        else:
            _stores.pop(rec, None)
            _idx_cache.pop(rec, None)
            _work.pop(rec, None)


def index(rec: str) -> dict:
    """Counts and revision of a recording's marks, without reading the marks themselves."""
    st = _stores.get(rec)
    if st is not None:
        return {"rev": st.rev, "counts": st.counts()}
    if rec not in _idx_cache:
        try:
            _idx_cache[rec] = json.loads((store.rec_dir(rec) / "marks" / "index.json").read_text())
        except (OSError, ValueError):
            st = _open(rec)
            return {"rev": st.rev, "counts": st.counts()}
    return _idx_cache[rec]


def revision(rec: str) -> int:
    """How many times this recording's marks have been changed. A result saved on disk remembers the
    revision it was calculated from, so it can tell whether it still matches the marks."""
    try:
        return int(index(rec)["rev"])
    except KeyError:
        return 0


@contextmanager
def batch(rec: str):
    """Several changes to one recording written to disk once, at the end."""
    st = _open(rec)
    with st.lock:
        st.depth += 1
        try:
            yield st
        finally:
            st.depth -= 1
            if st.depth == 0:
                st.flush()


def mark_id(label: str, source: str, t: float) -> str:
    return f"{label}.{source}.{int(round(t * 1e6))}"


def _keys(sources=None, labels=None):
    return [(lb, s) for lb in (labels or LABELS) for s in SOURCES if s in (sources or SOURCES)]


def _cut(a: np.ndarray, t0, t1) -> tuple[int, int]:
    return (0 if t0 is None else int(np.searchsorted(a, t0, side="left")),
            a.size if t1 is None else int(np.searchsorted(a, t1, side="right")))


def _rows(st: _Store, keys, t0, t1) -> list[dict]:
    out = []
    for lb, s in keys:
        a = st.arr[(lb, s)]
        i, j = _cut(a, t0, t1)
        out += [{"id": mark_id(lb, s, t), "t": float(t), "label": lb, "source": s} for t in a[i:j]]
    out.sort(key=lambda m: m["t"])
    return out


def query(rec: str, t0: float, t1: float, limit: int = 4000, sources=None) -> dict:
    st = _open(rec)
    keys = _keys(sources)
    n = 0
    for k in keys:
        i, j = _cut(st.arr[k], t0, t1)
        n += j - i
    if n > limit:
        return {"count": n, "marks": None}
    return {"count": n, "marks": _rows(st, keys, t0, t1)}


def add(rec: str, t: float, label: str, source: str = "manual") -> dict:
    if label not in LABELS:
        raise ValueError(f"Unknown label {label}")
    if source not in SOURCES:
        raise ValueError("source must be one of " + ", ".join(SOURCES))
    t = float(t)
    with batch(rec) as st:
        a = st.arr[(label, source)]
        i = int(np.searchsorted(a, t))
        if not ((i < a.size and abs(a[i] - t) < 1e-6) or (i > 0 and abs(a[i - 1] - t) < 1e-6)):
            st.set((label, source), np.insert(a, i, t))
    return {"id": mark_id(label, source, t), "t": t, "label": label, "source": source}


def bulk_add(rec: str, times: np.ndarray, label: str, source: str = "auto") -> int:
    times = np.asarray(times, dtype=np.float64)
    times = times[np.isfinite(times)]
    if times.size:
        with batch(rec) as st:
            st.set((label, source), np.unique(np.concatenate([st.arr[(label, source)], times])))
    return int(times.size)


def delete(rec: str, mid: str) -> dict | None:
    try:
        label, source, us = mid.split(".")
        t = int(us) / 1e6
    except ValueError:
        return None
    if label not in LABELS or source not in SOURCES:
        return None
    with batch(rec) as st:
        a = st.arr[(label, source)]
        if not a.size:
            return None
        j = int(np.searchsorted(a, t))
        i = min((k for k in (j - 1, j) if 0 <= k < a.size), key=lambda k: abs(a[k] - t))
        if abs(a[i] - t) > 2e-6:
            return None
        found = float(a[i])
        st.set((label, source), np.delete(a, i))
    return {"id": mid, "t": found, "label": label, "source": source, "rec": rec}


def clear(rec: str, source: str | None = None, labels: list[str] | None = None,
          t0: float | None = None, t1: float | None = None) -> int:
    n = 0
    with batch(rec) as st:
        for k in _keys((source,) if source else None, labels):
            a = st.arr[k]
            i, j = _cut(a, t0, t1)
            if j > i:
                n += j - i
                st.set(k, np.concatenate([a[:i], a[j:]]))
        st.touch()
    return n


KEEP_FOR_UNDO = 20000


def count_range(rec: str, t0: float, t1: float, sources=None) -> dict:
    st = _open(rec)
    out: dict = {}
    for lb, s in _keys(sources):
        i, j = _cut(st.arr[(lb, s)], t0, t1)
        if j > i:
            out[s] = out.get(s, 0) + (j - i)
    return out


def _take(st: _Store, spans: list) -> dict:
    """Remove the given (key, t_from, t_to, open ends) pieces; returns what was removed (if not too many) for undo."""
    n, kept = 0, []
    for k, lo, hi, strict in spans:
        a = st.arr[k]
        if strict:
            i, j = int(np.searchsorted(a, lo, side="right")), int(np.searchsorted(a, hi, side="left"))
        else:
            i, j = _cut(a, lo, hi)
        if j > i:
            n += j - i
            if n <= KEEP_FOR_UNDO:
                kept += [{"id": mark_id(k[0], k[1], t), "t": float(t), "label": k[0], "source": k[1]} for t in a[i:j]]
            st.set(k, np.concatenate([a[:i], a[j:]]))
    st.touch()
    kept.sort(key=lambda m: m["t"])
    return {"removed": n, "marks": kept if n <= KEEP_FOR_UNDO else None}


def remove_range(rec: str, t0: float, t1: float, sources=None) -> dict:
    """Delete every mark between t0 and t1 from the given sources. Returns them (if not too many) for undo."""
    with batch(rec) as st:
        return _take(st, [(k, t0, t1, False) for k in _keys(sources)])


def remove_beat(rec: str, t: float, sources=None, reach: float = 0.3) -> dict:
    """Delete all marks of the beat whose R peak is nearest to t: the R, the P/Q marks leading
    into it and the S/J/T marks that follow it, up to the neighbouring R peaks."""
    with batch(rec) as st:
        R = np.sort(np.concatenate([st.arr[("R", s)] for s in SOURCES if s in (sources or SOURCES)]))
        if not R.size:
            return {"removed": 0, "marks": [], "r": None}
        r = float(R[int(np.argmin(np.abs(R - t)))])
        if abs(r - t) > reach:
            return {"removed": 0, "marks": [], "r": None}
        before, after = R[R < r - SAME_BEAT], R[R > r + SAME_BEAT]
        prev = max(float(before[-1]) if before.size else -1e18, r - MAX_PRE)
        nxt = min(float(after[0]) if after.size else 1e18, r + MAX_POST)
        spans = []
        for lb, s in _keys(sources):
            if lb == "R":
                spans.append(((lb, s), r - SAME_BEAT, r + SAME_BEAT, False))
            elif lb in PRE:
                spans.append(((lb, s), prev + SAME_BEAT, r, True))
            else:
                spans.append(((lb, s), r, nxt - SAME_BEAT, True))
        return dict(_take(st, spans), r=r)


def restore(rec: str, items: list[dict]) -> int:
    """Put back marks removed by remove_range / remove_beat (undo)."""
    by: dict = {}
    for m in items:
        if m["label"] in LABELS and m["source"] in SOURCES:
            by.setdefault((m["label"], m["source"]), []).append(float(m["t"]))
    with batch(rec) as st:
        for k, ts in by.items():
            st.set(k, np.unique(np.concatenate([st.arr[k], np.asarray(ts)])))
    return sum(len(v) for v in by.values())


def times(rec: str, label: str, source: str | None = None,
          t0: float | None = None, t1: float | None = None) -> np.ndarray:
    st = _open(rec)
    parts = []
    for s in ((source,) if source else SOURCES):
        a = st.arr[(label, s)]
        i, j = _cut(a, t0, t1)
        parts.append(a[i:j])
    return parts[0] if len(parts) == 1 else np.sort(np.concatenate(parts))


def load(rec: str, t0: float | None = None, t1: float | None = None) -> dict:
    """All mark times as {(label, source): sorted array}, optionally limited to a time range."""
    st = _open(rec)
    if t0 is None and t1 is None:
        return dict(st.arr)
    a = None if t0 is None else t0 - 2 * MAX_POST
    b = None if t1 is None else t1 + 2 * MAX_POST
    out = {}
    for k, v in st.arr.items():
        i, j = _cut(v, a, b)
        out[k] = v[i:j]
    return out


def _merge_r(T: dict, sources=None) -> np.ndarray:
    out = np.zeros(0)
    for s in SOURCES:
        if s not in (sources or SOURCES):
            continue
        t = T[("R", s)]
        if out.size and t.size:
            i = np.clip(np.searchsorted(out, t), 1, out.size - 1) if out.size > 1 else np.zeros(t.size, int)
            near = np.minimum(np.abs(t - out[i]), np.abs(t - out[i - 1]))
            t = t[near > SAME_BEAT]
        out = np.sort(np.concatenate([out, t]))
    return out


def merged_r(rec: str, sources=None) -> np.ndarray:
    """R peaks from the given sources, one per beat (higher priority wins)."""
    return _merge_r({("R", s): times(rec, "R", s) for s in SOURCES}, sources)


def neighbor(rec: str, t: float, direction: int, label: str = "R", sources=None) -> float | None:
    st = _open(rec)
    best = None
    for s in SOURCES:
        if s not in (sources or SOURCES):
            continue
        a = st.arr[(label, s)]
        if direction > 0:
            i = int(np.searchsorted(a, t + SAME_BEAT, side="right"))
            if i < a.size and (best is None or a[i] < best):
                best = float(a[i])
        else:
            i = int(np.searchsorted(a, t - SAME_BEAT, side="left")) - 1
            if i >= 0 and (best is None or a[i] > best):
                best = float(a[i])
    return best


def stats(rec: str) -> dict:
    c = index(rec)["counts"]
    return {lb: {s: int(c.get(f"{lb}_{s}", 0)) for s in SOURCES} for lb in LABELS}


def assign(R: np.ndarray, m: np.ndarray, pre: bool) -> np.ndarray:
    """For each R, the time of the mark belonging to that beat, or NaN."""
    out = np.full(R.size, np.nan)
    if not R.size or not m.size:
        return out
    if pre:
        idx = np.searchsorted(R, m, side="left")
        ok = idx < R.size
        ok[ok] &= (R[idx[ok]] - m[ok]) < MAX_PRE
        out[idx[ok]] = m[ok]                    # latest mark before R wins
    else:
        idx = np.searchsorted(R, m, side="right") - 1
        ok = idx >= 0
        ok[ok] &= (m[ok] - R[idx[ok]]) < MAX_POST
        out[idx[ok][::-1]] = m[ok][::-1]        # earliest mark after R wins
    return out


def _beats(T: dict, sources=None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    R = _merge_r(T, sources)
    out = {}
    for lb in LABELS:
        if lb == "R":
            continue
        best = np.full(R.size, np.nan)
        for s in SOURCES:
            if s not in (sources or SOURCES):
                continue
            best = np.where(np.isfinite(best), best, assign(R, T[(lb, s)], lb in PRE))
        out[lb] = best
    return R, out


def per_beat(rec: str, sources=None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(R times, {label: time of that mark on each beat or NaN}), best source per beat."""
    return _beats(load(rec), sources)


def _intervals(T: dict, sources=None, t0: float | None = None, t1: float | None = None,
               skip: str | None = None) -> dict[str, np.ndarray]:
    """Per-beat intervals in ms. QTc uses Mitchell's mouse formula QT/sqrt(RR/100).
    skip: a recording id; the beats in its noisy stretches (see quality.py) then give no values."""
    R, a = _beats(T, sources)
    rr = np.full(R.size, np.nan)
    if R.size > 1:
        rr[1:] = np.diff(R) * 1000.0
    with np.errstate(invalid="ignore", divide="ignore"):
        qt = (a["Toff"] - a["Q"]) * 1000.0
        out = {
            "t_R_s": R,
            "RR_ms": rr,
            "HR_bpm": 60000.0 / rr,
            "PR_ms": (a["Q"] - a["Pon"]) * 1000.0,
            "QRS_ms": (a["J"] - a["Q"]) * 1000.0,
            "QT_ms": qt,
            "QTc_ms": qt / np.sqrt(rr / 100.0),
        }
    if skip:
        from . import quality
        bad = quality.inside(skip, R)
        if bad.any():
            first = bad.copy()
            first[1:] |= bad[:-1]                 # the interval that ends on the first good beat started in the noise
            out = {k: (v if k == "t_R_s" else np.where(first if k in ("RR_ms", "HR_bpm", "QTc_ms") else bad, np.nan, v))
                   for k, v in out.items()}
    if t0 is not None or t1 is not None:
        keep = (R >= (-np.inf if t0 is None else t0)) & (R <= (np.inf if t1 is None else t1))
        out = {k: v[keep] for k, v in out.items()}
    return out


def measurements(rec: str, sources=None, t0: float | None = None, t1: float | None = None, skip: bool = False) -> dict[str, np.ndarray]:
    return _intervals(load(rec, t0, t1), sources, t0, t1, rec if skip else None)


def _summarise(m: dict) -> dict:
    out = {"beats": int(m["t_R_s"].size), "metrics": {}}
    for k, v in m.items():
        if k == "t_R_s":
            continue
        ok = v[np.isfinite(v)]
        out["metrics"][k] = ({"n": int(ok.size), "mean": float(ok.mean()), "sd": float(ok.std()),
                              "median": float(np.median(ok))} if ok.size else {"n": 0})
    return out


def summary(rec: str, sources=None, t0: float | None = None, t1: float | None = None) -> dict:
    return _summarise(measurements(rec, sources, t0, t1))


def _qkey(rec: str, skip: bool):
    """Part of the key of a stored result: changes when the noisy stretches it left out change."""
    if not skip:
        return 1
    from . import quality
    return "1" + quality.stamp(rec)


def compare(rec: str, t0: float | None = None, t1: float | None = None, skip: bool = False) -> dict:
    """The same intervals computed four ways: best available mark per beat, and each source by itself."""
    sk = rec if skip else None
    if t0 is None and t1 is None:
        with HEAVY:
            return saved(rec, "measurements_whole" + ("_clean" if skip else ""),
                         lambda: _compare(_load_cached(rec), None, None, sk), algo=_qkey(rec, skip))
    return _compare(load(rec, t0, t1), t0, t1, sk)


_work: dict = {}


def work_summary(recs: list[str]) -> dict:
    """For the library: what has been done on each recording. Read from each recording's small index file."""
    from . import events
    out = {}
    for rec in recs:
        try:
            c = index(rec)["counts"]
        except KeyError:
            continue
        out[rec] = {"beats_ours": int(c.get("R_auto", 0)), "beats_ponemah": int(c.get("R_ponemah", 0)),
                    "by_hand": int(sum(c.get(f"{lb}_manual", 0) for lb in LABELS)),
                    "waves_ours": int(c.get("Q_auto", 0)), "reviewed": events.count_labels(rec),
                    "marks": int(sum(c.values()))}
    return out


def stats_saved(rec: str) -> dict:
    return stats(rec)


def _compare(T: dict, t0: float | None, t1: float | None, skip: str | None = None) -> dict:
    out = {"best": _summarise(_intervals(T, None, t0, t1, skip))}
    for s in SOURCES:
        out[s] = _summarise(_intervals(T, (s,), t0, t1, skip))
    return out


def csv(rec: str, sources=None, t0: float | None = None, t1: float | None = None, skip: bool = False) -> str:
    m = measurements(rec, sources, t0, t1, skip)
    keys = list(m)
    lines = [",".join(keys)]
    cols = [m[k] for k in keys]
    for i in range(cols[0].size):
        lines.append(",".join("" if not np.isfinite(c[i]) else f"{c[i]:.4f}" for c in cols))
    return "\n".join(lines) + "\n"


# ---- trends over time ----

RR_MIN, RR_MAX, RR_DEV = 40.0, 500.0, 0.25   # ms, ms, fraction of the local median


def _load_cached(rec: str, r_only: bool = False) -> dict:
    """All mark times of one recording (they are already held in memory, so this costs nothing)."""
    return load(rec)


def _nums(a) -> list:
    return [None if not np.isfinite(x) else round(float(x), 3) for x in a]


def trend(rec: str, bin_s: float = 60.0, sources=None, full: bool = False, duration: float | None = None, skip: bool = False) -> dict:
    """Heart rate, heart-rate variability and (with full=True) intervals in consecutive time bins.

    Only normal beat-to-beat intervals are used for heart rate and variability: an RR interval
    must lie between RR_MIN and RR_MAX and within RR_DEV of the median of the 11 beats around it,
    which drops missed beats, double detections and ectopic beats.
        HR     60000 / mean RR
        SDNN   standard deviation of the RR intervals in the bin
        RMSSD  root mean square of successive RR differences (both intervals normal and adjacent)
    Intervals (PR, QRS, QT, QTc) are the median of the beats in the bin.
    """
    from scipy.ndimage import median_filter
    bin_s = max(float(bin_s), 1.0)
    m = _intervals(_load_cached(rec, not full), sources, skip=rec if skip else None)
    R, rr = m["t_R_s"], m["RR_ms"]
    end = duration if duration else (float(R[-1]) if R.size else 0.0)
    nb = max(1, int(np.ceil(end / bin_s)))
    out = {"bin": bin_s, "t": [round((i + 0.5) * bin_s, 3) for i in range(nb)], "beats": int(R.size)}
    nan = np.full(nb, np.nan)
    if R.size < 3:
        for k in ("HR_bpm", "SDNN_ms", "RMSSD_ms"):
            out[k] = _nums(nan)
        out["n"], out["excluded_pct"] = [0] * nb, 0.0
        return out
    ok = np.isfinite(rr) & (rr >= RR_MIN) & (rr <= RR_MAX)
    filled = np.where(ok, rr, np.median(rr[ok]) if ok.any() else 100.0)
    med = median_filter(filled, size=11, mode="nearest")
    nn = ok & (np.abs(rr - med) <= RR_DEV * med)
    b = np.minimum((R / bin_s).astype(np.int64), nb - 1)
    n = np.bincount(b[nn], minlength=nb).astype(float)
    s1 = np.bincount(b[nn], weights=rr[nn], minlength=nb)
    s2 = np.bincount(b[nn], weights=rr[nn] ** 2, minlength=nb)
    pair = nn.copy()
    pair[1:] &= nn[:-1]
    pair[0] = False
    d = np.zeros(rr.size)
    d[1:] = np.where(pair[1:], rr[1:] - rr[:-1], 0.0)
    npair = np.bincount(b[pair], minlength=nb).astype(float)
    sd2 = np.bincount(b[pair], weights=d[pair] ** 2, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        out["HR_bpm"] = _nums(np.where(n >= 5, 60000.0 / mean, np.nan))
        out["SDNN_ms"] = _nums(np.where(n >= 10, np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0)), np.nan))
        out["RMSSD_ms"] = _nums(np.where(npair >= 10, np.sqrt(sd2 / npair), np.nan))
    out["n"] = [int(x) for x in n]
    out["excluded_pct"] = round(100.0 * float((~nn[1:]).sum()) / max(1, rr.size - 1), 2)
    out["skipped_noise"] = bool(skip)
    if full:
        edges = np.searchsorted(b, np.arange(nb + 1))
        for k in ("PR_ms", "QRS_ms", "QT_ms", "QTc_ms"):
            v, res = m[k], nan.copy()
            fin = np.isfinite(v)
            for i in range(nb):
                seg = v[edges[i]:edges[i + 1]]
                seg = seg[fin[edges[i]:edges[i + 1]]]
                if seg.size >= 5:
                    res[i] = np.median(seg)
            out[k] = _nums(res)
    return out


def trend_cached(rec: str, bin_s: float, sources=None, full: bool = False, duration: float | None = None, skip: bool = False) -> dict:
    with HEAVY:
        key = (rec, revision(rec), float(bin_s), tuple(sources or SOURCES), full, _qkey(rec, skip))
        hit = _mem.setdefault("trend", {})
        if key not in hit:
            if len(hit) > 12:
                hit.clear()
            name = f"trend_{bin_s:g}s_{'+'.join(sources or SOURCES)}_{'full' if full else 'hr'}" + ("_clean" if skip else "")
            hit[key] = saved(rec, name, lambda: trend(rec, bin_s, sources, full, duration, skip), algo=_qkey(rec, skip))
        return hit[key]


# ---- saved results ----

def _results_file():
    return store.DATA_DIR / "saved_results.json"


def _results() -> list[dict]:
    try:
        return json.loads(_results_file().read_text())
    except (OSError, ValueError):
        pass
    out = []
    con = legacy_db()                      # results saved with an earlier version
    if con is not None:
        try:
            for r in con.execute("SELECT id,rec,rec_name,name,t0,t1,created,data FROM analyses ORDER BY created"):
                out.append({"id": r[0], "rec": r[1], "rec_name": r[2], "name": r[3], "t0": r[4], "t1": r[5],
                            "created": r[6], "columns": json.loads(r[7])})
        except sqlite3.Error:
            pass
        finally:
            con.close()
    return out


def _results_write(rows: list[dict]) -> None:
    store.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _results_file().with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    store.swap(tmp, _results_file())
def save_analysis(rec: str, rec_name: str, name: str, t0: float | None, t1: float | None) -> dict:
    data = {k: v for k, v in compare(rec, t0, t1).items() if isinstance(v, dict)}
    with _open_lock:
        rows = _results()
        row = {"id": max((r["id"] for r in rows), default=0) + 1, "rec": rec, "rec_name": rec_name, "name": name,
               "t0": t0, "t1": t1, "created": time.time(), "columns": data}
        _results_write(rows + [row])
    return row


def list_analyses() -> list[dict]:
    return sorted(_results(), key=lambda r: -r["created"])


def delete_analysis(aid: int) -> bool:
    with _open_lock:
        rows = _results()
        keep = [r for r in rows if r["id"] != aid]
        if len(keep) == len(rows):
            return False
        _results_write(keep)
    return True


def analyses_csv() -> str:
    keys = ["HR_bpm", "RR_ms", "PR_ms", "QRS_ms", "QT_ms", "QTc_ms"]
    head = ["saved_name", "animal", "saved_at", "range_start_s", "range_end_s", "marks_used", "beats"]
    for k in keys:
        head += [k + "_median", k + "_mean", k + "_sd", k + "_n"]
    q = lambda x: '"' + str(x).replace('"', '""') + '"'
    lines = [",".join(head)]
    for a in list_analyses():
        for col, c in a["columns"].items():
            if not c["beats"]:
                continue
            row = [q(a["name"]), q(a["rec_name"]), time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(a["created"])),
                   "" if a["t0"] is None else f"{a['t0']:.3f}", "" if a["t1"] is None else f"{a['t1']:.3f}",
                   col, str(c["beats"])]
            for k in keys:
                mm = c["metrics"].get(k, {"n": 0})
                row += ([f"{mm['median']:.3f}", f"{mm['mean']:.3f}", f"{mm['sd']:.3f}", str(mm["n"])]
                        if mm.get("n") else ["", "", "", "0"])
            lines.append(",".join(row))
    return "\n".join(lines) + "\n"
