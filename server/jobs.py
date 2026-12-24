"""Background analysis of a recording, so a mouse is ready to look at without doing each step by hand.

One recording at a time, in the order asked for. Steps:
    1. find the beats and mark P, QRS and T (marks placed by hand are kept)
    2. flag noisy stretches
    3. interval measurements of the whole recording
    4. heart rate and interval trends
    5. arrhythmia search
Everything is stored beside the recording, so opening it later is quick. Progress is kept in memory
only: if the program is closed while a job runs, the recording simply shows as not analysed.
"""
from __future__ import annotations

import json
import queue
import threading
import time

from . import delineate, detect, events, marks, quality, store

CHUNK_S = 1800.0
STEPS = ["Finding beats and marking waves", "Checking signal quality", "Measuring intervals",
         "Heart rate and trends", "Looking for arrhythmias"]

_jobs: dict[str, dict] = {}
_q: queue.Queue = queue.Queue()
_lock = threading.Lock()
_worker = None


def done_path(rec: str):
    return store.rec_dir(rec) / "analysis" / "auto.json"


def last_done(rec: str) -> dict | None:
    try:
        return json.loads(done_path(rec).read_text())
    except (OSError, ValueError):
        return None


def status() -> dict:
    with _lock:
        return {k: dict(v) for k, v in _jobs.items()}


def start(rec: str, remark: bool = True) -> dict:
    """Queue the analysis of one recording. remark=False keeps the wave marks as they are and only redoes the rest."""
    global _worker
    store.get_meta(rec)
    with _lock:
        j = _jobs.get(rec)
        if j and j["state"] in ("queued", "running"):
            return dict(j)
        j = _jobs[rec] = {"rec": rec, "state": "queued", "step": 0, "steps": len(STEPS), "label": "Waiting for its turn",
                          "frac": 0.0, "queued": time.time(), "remark": bool(remark)}
        _q.put(rec)
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_loop, daemon=True, name="analysis")
            _worker.start()
        return dict(j)


def _set(rec: str, **kw) -> None:
    with _lock:
        _jobs[rec].update(kw)


def _loop() -> None:
    while True:
        rec = _q.get()
        t = time.time()
        try:
            _set(rec, state="running", started=t)
            _run(rec)
            _set(rec, state="done", frac=1.0, label="Ready", finished=time.time())
        except Exception as e:  # noqa: BLE001
            _set(rec, state="error", label=f"{type(e).__name__}: {e}", finished=time.time())


def _run(rec: str) -> None:
    meta = store.get_meta(rec)
    dur = meta["duration"]
    ch = quality.ecg_channel(meta)
    if meta["channels"][ch]["fs"] < 200:
        raise ValueError("No ECG channel in this recording")
    step = lambda i, f=0.0: _set(rec, step=i + 1, label=STEPS[i], frac=(i + f) / len(STEPS))
    t_start = time.time()
    report = {"beats": 0}
    if _jobs[rec]["remark"]:
        step(0)
        # All the beats first, then the waves: a beat's waves are worked out with its neighbours,
        # so the neighbours must be in place for the result to be the same as a later re-mark of that beat.
        marks.clear(rec, source="auto")           # a fresh analysis: no automatic mark of an earlier one is left behind
        a = 0.0
        while a < dur:
            b = min(dur, a + CHUNK_S)
            detect.detect_r(rec, ch, avoid=("manual",), t0=a, t1=b)
            a = b
            _set(rec, frac=0.2 * a / dur)
        a = 0.0
        while a < dur:
            b = min(dur, a + CHUNK_S)
            try:
                delineate.remark(rec, ch, a, b, anchor="existing", jwave=False)    # the same rules as the C and W keys
            except ValueError:
                pass                              # a stretch with no beats in it (signal lost): nothing to mark there
            a = b
            # the first step is by far the longest: it gets most of the bar
            _set(rec, frac=0.2 + 0.6 * a / dur)
    big = lambda i, f=0.0: _set(rec, step=i + 1, label=STEPS[i], frac=0.8 + 0.2 * (i - 1 + f) / (len(STEPS) - 1))
    big(1)
    quality.forget(rec)
    try:
        quality._path(rec).unlink()
    except OSError:
        pass
    q = quality.get(rec, compute=True)
    big(2)
    marks.compare(rec, None, None, skip=True)
    marks.stats_saved(rec)
    big(3)
    strip = max(10, int(-(-dur // 3000)) * 10)            # the bin of the heart-rate strip at the top of the viewer
    marks.trend_cached(rec, strip, None, False, dur, True)
    marks.trend_cached(rec, 600.0, None, True, dur, True)  # used by the report
    big(4)
    ev = events.find(rec)
    try:
        from . import report as _report
        _report.build(rec)                                 # with the usual light times, so the report opens at once
    except Exception:  # noqa: BLE001
        pass
    report.update(beats=ev.get("beats", 0), events=ev.get("total", 0), noisy_pct=q["pct"], seconds=round(time.time() - t_start, 1),
                  done=time.time(), remark=_jobs[rec]["remark"], rules={"delineate": [delineate.END_FRAC, delineate.END_FLOOR], "events": events.ALGO})
    try:
        done_path(rec).parent.mkdir(parents=True, exist_ok=True)
        done_path(rec).write_text(json.dumps(report))
    except OSError:
        pass
