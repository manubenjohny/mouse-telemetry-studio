"""HTTP server: JSON/binary API plus the static web app.

Standard library only, so there is nothing to install beyond numpy/scipy.
Handlers are plain functions in a route table, so moving to FastAPI later
is a mechanical change.

    python -m server.app            # http://127.0.0.1:8321
    python -m server.app --lan      # also reachable from phones on the same network
"""
from __future__ import annotations

import argparse
import sys
import json
import mimetypes
import re
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import avgbeat, clean, delineate, detect, events, importers, jobs, learn, marks, ponemah, quality, report, shapes, storage, store, synth

# the pages: beside the program when run from source, inside the bundle when run as the packaged app
WEB = (Path(getattr(sys, "_MEIPASS")) if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent) / "web"


class Raw:
    def __init__(self, body: bytes, ctype: str, headers: dict | None = None):
        self.body, self.ctype, self.headers = body, ctype, headers or {}


# ---- handlers: (path params, query dict, json body, request) -> dict | Raw ----

def recordings(p, q, body, req):
    return store.list_recordings()


def demo(p, q, body, req):
    minutes = min(float(q.get("minutes", 30)), 24 * 60)
    meta, _ = synth.generate(duration=minutes * 60.0)
    return meta


def import_upload(p, q, body, req):
    name = Path(q.get("name", "upload")).name
    length = int(req.headers.get("Content-Length", 0))
    if length <= 0:
        raise ValueError("Empty upload")
    tmp_dir = store.DATA_DIR / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / uuid.uuid4().hex
    try:
        with open(tmp, "wb") as f:
            left = length
            while left > 0:
                blk = req.rfile.read(min(left, 1 << 20))
                if not blk:
                    raise ValueError("Upload interrupted")
                f.write(blk)
                left -= len(blk)
        fs = float(q["fs"]) if q.get("fs") else None
        have = store.find_source(lambda m, src: src.get("format") == "file" and src.get("filename") == name and src.get("bytes") == length)
        if have:                                 # the same file was added before: open it instead of copying it again
            return dict(have, already=True)
        meta = importers.import_file(tmp, name, fs)
        meta["source"] = {"format": "file", "filename": name, "bytes": length}
        (store.rec_dir(meta["id"]) / "meta.json").write_text(json.dumps(store.with_info(meta)))
        if q.get("analyse") != "0":
            _auto(meta["id"])
        return meta
    finally:
        tmp.unlink(missing_ok=True)


def _auto(rec):
    """Start the background analysis of a recording that was just added (quietly skipped if it has no ECG)."""
    try:
        meta = store.get_meta(rec)
        if meta["channels"][quality.ecg_channel(meta)]["fs"] >= 200:
            jobs.start(rec)
    except Exception:  # noqa: BLE001
        pass


def _skip(q):
    return q.get("skip") in ("1", "true")


def analyse(p, q, body, req):
    return jobs.start(p["rec"], bool((body or {}).get("marks", True)))


def jobs_status(p, q, body, req):
    return jobs.status()


def quality_get(p, q, body, req):
    store.get_meta(p["rec"])
    return quality.get(p["rec"], compute=True)


def avg_beat(p, q, body, req):
    t0, t1 = _range(q)
    return avgbeat.average(p["rec"], t0, t1, marks.parse_sources(q.get("sources")), _skip(q))


def ai_get(p, q, body, req):
    return learn.overview()


def ai_train(p, q, body, req):
    return learn.train_all()


def shapes_get(p, q, body, req):
    store.get_meta(p["rec"])
    return shapes.get(p["rec"], stale=True) or {"groups": None}


def shapes_make(p, q, body, req):
    with marks.HEAVY:
        return shapes.compute(p["rec"])


def shapes_name(p, q, body, req):
    return shapes.name(p["rec"], int(body["group"]), body.get("name", ""))


def shapes_more(p, q, body, req):
    return {"examples": shapes.more(p["rec"], int(q["group"]), 40, int(q.get("seed", 0)))}


def ai_suggest(p, q, body, req):
    return {"beats": learn.suggest(p["rec"], q.get("label", "Toff"))}


def learned_get(p, q, body, req):
    return learn.predict_wave(p["rec"], q.get("label", "Toff"), float(q["t0"]), float(q["t1"]))


def learned_apply(p, q, body, req):
    b = body or {}
    return learn.apply(p["rec"], float(b["t0"]), float(b["t1"]), None if b.get("beat") is None else float(b["beat"]),
                       [b["label"]] if b.get("label") else None)


def report_data(p, q, body, req):
    return report.build(p["rec"], q.get("on", "07:00"), q.get("off", "19:00"), q.get("skip", "1") in ("1", "true"))


def version(p, q, body, req):
    from . import config
    return {"name": "Mouse Telemetry Studio", "version": config.VERSION}


def storage_get(p, q, body, req):
    return storage.summary()


def storage_location(p, q, body, req):
    _local_only(req)
    return storage.set_location(body["path"], body.get("mode", "move"))


def storage_clean(p, q, body, req):
    _local_only(req)
    return storage.clean(body["what"])


def storage_open(p, q, body, req):
    _local_only(req)
    return storage.open_folder((body or {}).get("rec"))


def _local_only(req):
    # these endpoints read folders on this computer, so never serve them to other machines
    if req.client_address[0] not in ("127.0.0.1", "::1"):
        raise PermissionError("Folder import is only available on the computer running the server")


def ponemah_scan(p, q, body, req):
    _local_only(req)
    return ponemah.scan(body["path"])


def ponemah_import(p, q, body, req):
    _local_only(req)
    meta = ponemah.import_subject(body["path"], body["subject"], bool(body.get("marks", True)),
                                  bool(body.get("all_channels", False)))
    if not meta.get("already") and (body.get("expt") or body.get("group")):
        meta = store.set_info(meta["id"], {"expt": body.get("expt") or None, "group": body.get("group") or None})
    if not meta.get("already") and body.get("analyse", True):
        _auto(meta["id"])
    return meta


def library(p, q, body, req):
    recs = store.list_recordings()
    work = marks.work_summary([m["id"] for m in recs])
    running = jobs.status()
    out = []
    for m in recs:
        src = m.get("source") if isinstance(m.get("source"), dict) else None
        out.append({k: m.get(k) for k in ("id", "name", "project", "expt", "mouse", "group", "session", "start", "duration", "created")}
                   | {"work": work.get(m["id"], {}), "auto": jobs.last_done(m["id"]), "job": running.get(m["id"]),
                      "ecg": m["channels"][quality.ecg_channel(m)]["fs"] >= 200,
                      "from": src.get("format") if src else None,
                      # a Ponemah import writes its source details last, so a real recording without them was cut short
                      "incomplete": src is None and bool(work.get(m["id"], {}).get("beats_ponemah"))})
    return out


def rec_info(p, q, body, req):
    return store.set_info(p["rec"], body or {})


def rec_delete(p, q, body, req):
    store.get_meta(p["rec"])
    marks.forget(p["rec"])
    events.forget(p["rec"])
    quality.forget(p["rec"])
    store.delete_recording(p["rec"])
    return {"ok": True}


def data(p, q, body, req):
    args = (p["rec"], int(q.get("ch", 0)), float(q["t0"]), float(q["t1"]), int(q.get("px", 1500)))
    note = ""
    if q.get("clean") in clean.MODES:
        w = clean.window(*args, q["clean"])
        if w is None:
            note = "zoom"                       # too long a stretch to clean on the fly: plain signal sent
        else:
            kind, t0, dt, arr, info = w
            note = q["clean"] + (f";{info['averaged']};{info['kept']}" if "averaged" in info else "")
    if not note or note == "zoom":
        kind, t0, dt, arr = store.window(*args)
    return Raw(arr.tobytes(), "application/octet-stream",
               {"X-Kind": kind, "X-T0": repr(t0), "X-Dt": repr(dt), "X-Clean": note})


def marks_get(p, q, body, req):
    return marks.query(p["rec"], float(q["t0"]), float(q["t1"]), int(q.get("limit", 4000)),
                       marks.parse_sources(q.get("sources")))


def marks_add(p, q, body, req):
    rec = p["rec"]
    meta = store.get_meta(rec)
    t, label = float(body["t"]), body["label"]
    if body.get("snap") and label == "R":
        ch = int(body.get("ch", 0))
        fs = meta["channels"][ch]["fs"]
        x = store.raw(rec, ch, meta)
        i = min(max(int(round(t * fs)), 0), len(x) - 1)
        t = detect.snap_r(x, i, fs) / fs
    t = min(max(t, 0.0), meta["duration"])
    return marks.add(rec, t, label, body.get("source", "manual"))


def mark_delete(p, q, body, req):
    m = marks.delete(p["rec"], p["mid"])
    if m is None:
        raise KeyError("mark")
    return m


def next_mark(p, q, body, req):
    return {"t": marks.neighbor(p["rec"], float(q["t"]), int(q.get("dir", 1)), q.get("label", "R"),
                                marks.parse_sources(q.get("sources")))}


def run_detect(p, q, body, req):
    return detect.detect_r(p["rec"], int((body or {}).get("ch", 0)))


def run_remark(p, q, body, req):
    b = body or {}
    num = lambda k: None if b.get(k) is None else float(b[k])
    return delineate.remark(p["rec"], int(b.get("ch", 0)), num("t0"), num("t1"), b.get("anchor", "existing"),
                            int(b.get("polarity", 0)), bool(b.get("jwave", False)), num("beat"))


def win_hr(p, q, body, req):
    import numpy as np
    """Heart rate of a stretch (what is on screen), from the R marks of the chosen sources."""
    t0, t1 = float(q["t0"]), float(q["t1"])
    if t1 - t0 > 3700:
        raise ValueError("Too long a stretch")
    src = tuple(s for s in (q.get("sources") or "").split(",") if s in marks.SOURCES) or None
    R = marks._merge_r({("R", k): marks.times(p["rec"], "R", k, t0, t1) for k in marks.SOURCES}, src)   # R marks only: quick
    R = R[(R >= t0) & (R <= t1)]
    rr = np.diff(R)
    rr = rr[(rr > 0.03) & (rr < 2.0)]
    if rr.size < 1:
        return {"beats": int(R.size), "hr": None}
    hr = 60.0 / rr
    return {"beats": int(R.size), "hr": float(60.0 / np.median(rr)), "mean": float(60.0 / rr.mean()),
            "lo": float(np.percentile(hr, 5)), "hi": float(np.percentile(hr, 95))}    # 5th to 95th centile: single odd beats do not set the range


def run_propagate(p, q, body, req):
    store.get_meta(p["rec"])
    return detect.propagate(p["rec"])


def clear_auto(p, q, body, req):
    return {"removed": marks.clear(p["rec"], source="auto")}


def stats(p, q, body, req):
    return marks.stats_saved(p["rec"])


def _range(q):
    f = lambda k: float(q[k]) if q.get(k) not in (None, "") else None
    return f("t0"), f("t1")


def measurements(p, q, body, req):
    meta = store.get_meta(p["rec"])
    t0, t1 = _range(q)
    cols = marks.compare(p["rec"], t0, t1, _skip(q))
    qual = quality.get(p["rec"]) if _skip(q) else None
    return {"noise": None if not qual else {"pct": qual["pct"], "bad_s": qual["bad_s"]}, "recording": {"id": meta["id"], "name": meta["name"], "start": meta.get("start"),
                          "duration": meta["duration"]},
            "range": [t0, t1], "computed": cols.pop("computed", None) or __import__("time").time(),
            "from_file": bool(cols.pop("from_file", False)),
            "columns": cols}


def measurements_csv(p, q, body, req):
    meta = store.get_meta(p["rec"])
    t0, t1 = _range(q)
    src = q.get("sources") or "best"
    tag = src.replace(",", "+") + ("" if t0 is None else f"_{t0:.0f}-{t1:.0f}s")
    name = re.sub(r"[^A-Za-z0-9._+-]+", "_", f"{meta['name']}_{tag}")
    return Raw(marks.csv(p["rec"], marks.parse_sources(q.get("sources")), t0, t1, _skip(q)).encode(), "text/csv",
               {"Content-Disposition": f'attachment; filename="{name}_beats.csv"'})


def _trend(p, q):
    meta = store.get_meta(p["rec"])
    full = q.get("full") in ("1", "true")
    return meta, marks.trend_cached(p["rec"], float(q.get("bin", 60)), marks.parse_sources(q.get("sources")),
                                    full, meta["duration"], _skip(q))


EV_TREND = ("altqrs", "vrun", "bigeminy", "couplet", "pvc", "vbeat", "avblock", "pause", "af", "early", "run")
EV_VENT = ("altqrs", "vrun", "bigeminy", "couplet", "pvc")


def _event_trend(rec, t, level, sources):
    """Events per hour in each time bin of a trend, by kind. Counts what the Arrhythmias list shows at the
    given setting (strict / balanced / all), leaves out what a person removed and adds what they entered."""
    import numpy as np
    d = events.reviewed(rec, sources)
    floor = {"strict": d["levels"]["strict"], "balanced": d["levels"]["balanced"]}.get(level, 0)
    b = float(t["bin"])
    centres = np.asarray(t["t"], dtype=float)
    if centres.size == 0:
        return {}
    edges = np.concatenate([centres - b / 2, [centres[-1] + b / 2]])
    out, per_hour = {}, 3600.0 / b
    counted = [e for e in d["events"] if e.get("verdict") != "reject"
               and (e.get("verdict") in ("real", "added") or e.get("conf", 100) >= floor)]
    for k in EV_TREND:
        ts = [e["t"] for e in counted if e["type"] == k]
        out["ev:" + k] = [round(float(c) * per_hour, 2) for c in np.histogram(ts, bins=edges)[0]]
    out["ev:vent"] = [round(float(c) * per_hour, 2) for c in np.histogram([e["t"] for e in counted if e["type"] in EV_VENT], bins=edges)[0]]
    burden = np.zeros(centres.size)                     # share of each bin spent in alternating QRS
    for e in counted:
        if e["type"] == "altqrs" and e["t1"] > e["t"]:
            i0, i1 = int(np.searchsorted(edges, e["t"], "right")) - 1, int(np.searchsorted(edges, e["t1"], "left")) - 1
            for i in range(max(i0, 0), min(i1, centres.size - 1) + 1):
                burden[i] += max(0.0, min(e["t1"], edges[i + 1]) - max(e["t"], edges[i]))
    out["ev:altpct"] = [round(float(v) / b * 100.0, 2) for v in burden]
    out["ev_level"], out["ev_counted"] = level, len(counted)
    return out


def trend(p, q, body, req):
    meta, t = _trend(p, q)
    if q.get("ev"):
        t = dict(t, **_event_trend(p["rec"], t, q["ev"], marks.parse_sources(q.get("sources"))))
    return dict(t, recording={"id": meta["id"], "name": meta["name"], "start": meta.get("start"),
                              "duration": meta["duration"]})


def trend_csv(p, q, body, req):
    meta, t = _trend(p, dict(q, full="1"))
    keys = [k for k in ("HR_bpm", "SDNN_ms", "RMSSD_ms", "PR_ms", "QRS_ms", "QT_ms", "QTc_ms") if k in t]
    names = list(keys)
    if q.get("ev"):
        t = dict(t, **_event_trend(p["rec"], t, q["ev"], marks.parse_sources(q.get("sources"))))
        for k in EV_TREND + ("vent",):
            keys.append("ev:" + k)
            names.append(("ventricular_events_all" if k == "vent" else re.sub(r"[^a-z0-9]+", "_", events.NAMES[k].lower()).strip("_")) + "_per_hour")
        keys.append("ev:altpct")
        names.append("alternating_qrs_pct_of_time")
    lines = ["bin_start_s,bin_end_s,normal_beats," + ",".join(names)]
    for i, c in enumerate(t["t"]):
        lines.append(f"{c - t['bin'] / 2:.1f},{c + t['bin'] / 2:.1f},{t['n'][i]}," +
                     ",".join("" if t[k][i] is None else str(t[k][i]) for k in keys))
    name = re.sub(r"[^A-Za-z0-9._+-]+", "_", f"{meta['name']}_trend_{t['bin']:.0f}s_{q.get('sources') or 'best'}")
    return Raw(("\n".join(lines) + "\n").encode(), "text/csv",
               {"Content-Disposition": f'attachment; filename="{name}.csv"'})


def rhythm_events(p, q, body, req):
    store.get_meta(p["rec"])
    return events.reviewed(p["rec"], marks.parse_sources(q.get("sources")))


def event_label(p, q, body, req):
    store.get_meta(p["rec"])
    t = float(body["t"])
    return events.set_label(p["rec"], t, float(body.get("t1", t)), body["type"], body.get("verdict"), str(body.get("note") or ""))


def events_mine(p, q, body, req):
    """The rhythm events a person entered by hand (cheap: no analysis is run)."""
    store.get_meta(p["rec"])
    return {"events": [e for e in events.labels(p["rec"]) if e["verdict"] == "added"], "names": events.NAMES}


def events_csv(p, q, body, req):
    meta = store.get_meta(p["rec"])
    name = re.sub(r"[^A-Za-z0-9._+-]+", "_", meta["name"])
    return Raw(events.csv(p["rec"]).encode(), "text/csv",
               {"Content-Disposition": f'attachment; filename="{name}_rhythm_events.csv"'})


def marks_count(p, q, body, req):
    return marks.count_range(p["rec"], float(q["t0"]), float(q["t1"]), marks.parse_sources(q.get("sources")))


def marks_remove(p, q, body, req):
    store.get_meta(p["rec"])
    src = marks.parse_sources(body.get("sources"))
    if body.get("beat") is not None:
        return marks.remove_beat(p["rec"], float(body["beat"]), src)
    return marks.remove_range(p["rec"], float(body["t0"]), float(body["t1"]), src)


def marks_restore(p, q, body, req):
    store.get_meta(p["rec"])
    return {"restored": marks.restore(p["rec"], body["marks"])}


def analyses(p, q, body, req):
    return marks.list_analyses()


def analysis_save(p, q, body, req):
    meta = store.get_meta(p["rec"])
    num = lambda k: None if body.get(k) is None else float(body[k])
    name = str(body.get("name") or "").strip()[:120] or meta["name"]
    return marks.save_analysis(p["rec"], meta["name"], name, num("t0"), num("t1"))


def analysis_delete(p, q, body, req):
    if not marks.delete_analysis(int(p["aid"])):
        raise KeyError("saved result")
    return {"ok": True}


def analyses_csv(p, q, body, req):
    return Raw(marks.analyses_csv().encode(), "text/csv",
               {"Content-Disposition": 'attachment; filename="saved_results.csv"'})


R = r"(?P<rec>[0-9a-f]+)"
ROUTES = [(m, re.compile("^" + pat + "$"), fn) for m, pat, fn in [
    ("GET", r"/api/recordings", recordings),
    ("GET", r"/api/version", version),
    ("GET", rf"/api/rec/{R}/events/mine", events_mine),
    ("GET", r"/api/library", library),
    ("POST", r"/api/rec/(?P<rec>\w+)/info", rec_info),
    ("POST", r"/api/demo", demo),
    ("POST", r"/api/import", import_upload),
    ("POST", r"/api/ponemah/scan", ponemah_scan),
    ("POST", r"/api/ponemah/import", ponemah_import),
    ("DELETE", rf"/api/rec/{R}", rec_delete),
    ("GET", rf"/api/rec/{R}/data", data),
    ("GET", rf"/api/rec/{R}/marks", marks_get),
    ("POST", rf"/api/rec/{R}/marks", marks_add),
    ("DELETE", rf"/api/rec/{R}/marks/(?P<mid>[A-Za-z]+\.[a-z]+\.-?\d+)", mark_delete),
    ("GET", rf"/api/rec/{R}/next", next_mark),
    ("POST", rf"/api/rec/{R}/detect", run_detect),
    ("POST", rf"/api/rec/{R}/propagate", run_propagate),
    ("POST", rf"/api/rec/{R}/remark", run_remark),
    ("GET", rf"/api/rec/{R}/winhr", win_hr),
    ("POST", rf"/api/rec/{R}/analyse", analyse),
    ("GET", r"/api/jobs", jobs_status),
    ("GET", r"/api/ai", ai_get),
    ("POST", r"/api/ai/train", ai_train),
    ("GET", rf"/api/rec/{R}/shapes", shapes_get),
    ("POST", rf"/api/rec/{R}/shapes", shapes_make),
    ("POST", rf"/api/rec/{R}/shapes/name", shapes_name),
    ("GET", rf"/api/rec/{R}/shapes/more", shapes_more),
    ("GET", rf"/api/rec/{R}/suggest", ai_suggest),
    ("GET", rf"/api/rec/{R}/learned", learned_get),
    ("POST", rf"/api/rec/{R}/learned", learned_apply),
    ("GET", r"/api/storage", storage_get),
    ("POST", r"/api/storage/location", storage_location),
    ("POST", r"/api/storage/clean", storage_clean),
    ("POST", r"/api/storage/open", storage_open),
    ("GET", rf"/api/rec/{R}/quality", quality_get),
    ("GET", rf"/api/rec/{R}/avgbeat", avg_beat),
    ("GET", rf"/api/rec/{R}/report", report_data),
    ("POST", rf"/api/rec/{R}/clear-auto", clear_auto),
    ("GET", rf"/api/rec/{R}/stats", stats),
    ("GET", rf"/api/rec/{R}/measurements", measurements),
    ("GET", rf"/api/rec/{R}/measurements\.csv", measurements_csv),
    ("GET", rf"/api/rec/{R}/events", rhythm_events),
    ("GET", rf"/api/rec/{R}/events\.csv", events_csv),
    ("POST", rf"/api/rec/{R}/events/label", event_label),
    ("GET", rf"/api/rec/{R}/trend", trend),
    ("GET", rf"/api/rec/{R}/trend\.csv", trend_csv),
    ("GET", rf"/api/rec/{R}/marks/count", marks_count),
    ("POST", rf"/api/rec/{R}/marks/remove", marks_remove),
    ("POST", rf"/api/rec/{R}/marks/restore", marks_restore),
    ("GET", r"/api/analyses", analyses),
    ("GET", r"/api/analyses\.csv", analyses_csv),
    ("POST", rf"/api/rec/{R}/analyses", analysis_save),
    ("DELETE", r"/api/analyses/(?P<aid>\d+)", analysis_delete),
]]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _dispatch(self, method: str):
        url = urlparse(self.path)
        path = unquote(url.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if path.startswith("/api/"):
            for m, rx, fn in ROUTES:
                match = rx.match(path) if m == method else None
                if not match:
                    continue
                try:
                    body = None
                    if method == "POST" and fn is not import_upload:
                        n = int(self.headers.get("Content-Length", 0))
                        body = json.loads(self.rfile.read(n)) if n else {}
                    res = fn(match.groupdict(), q, body, self)
                    if isinstance(res, Raw):
                        self._send(200, res.body, res.ctype, res.headers)
                    else:
                        self._json(200, res)
                except KeyError as e:
                    self._json(404, {"error": f"Not found: {e}"})
                except PermissionError as e:
                    self._json(403, {"error": str(e)})
                except (ValueError, TypeError) as e:
                    self._json(400, {"error": str(e)})
                except Exception as e:  # noqa: BLE001
                    self._json(500, {"error": f"{type(e).__name__}: {e}"})
                return
            self.close_connection = True
            return self._json(404, {"error": "No such endpoint"})
        if method != "GET":
            return self._json(405, {"error": "Method not allowed"})
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        f = (WEB / rel).resolve()
        if WEB not in f.parents or not f.is_file():
            return self._json(404, {"error": "Not found"})
        self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")


def make_server(port: int = 8321, host: str = "127.0.0.1"):
    return ThreadingHTTPServer((host, port), Handler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8321)
    ap.add_argument("--lan", action="store_true", help="listen on all interfaces (no login: trusted networks only)")
    a = ap.parse_args()
    host = "0.0.0.0" if a.lan else "127.0.0.1"
    srv = make_server(a.port, host)
    print(f"Mouse Telemetry Studio running at http://127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
