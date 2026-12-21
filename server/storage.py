"""What is stored where, and moving it: the Storage view of the Library.

Everything the program keeps is inside one data folder (see config.py). Each recording is one
self-contained folder there:
    meta.json            name, experiment, group, where the original files were
    ch<N>_L<k>.f32       the program's own copy of the signal (L0) and smaller versions for zooming out
    marks/               the marks, one small array per wave and source, plus index.json
    verdicts.json        arrhythmia events confirmed, removed or added by a person
    analysis/            stored results (measurements, trends, events found, noise, report)
The original files a recording was imported from are never needed again and never changed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import config, events, jobs, marks, quality, store

_move: dict = {"state": "idle"}
_lock = threading.Lock()
OLD_S = 3600.0           # leftovers younger than this may belong to an import that is still running


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    n = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                n += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return n


def _legacy_files() -> list[Path]:
    return [p for p in (store.DATA_DIR / n for n in ("marks.db", "marks.db-wal", "marks.db-shm")) if p.exists()]


def _leftovers() -> list[Path]:
    out = []
    if store.DATA_DIR.is_dir():
        for p in store.DATA_DIR.iterdir():
            if p.is_dir() and p.name != "models" and not (p / "meta.json").exists():
                out.append(p)
    return out


def summary() -> dict:
    d = store.DATA_DIR
    recs = []
    for m in store.list_recordings():
        rd = store.rec_dir(m["id"])
        src = m.get("source") if isinstance(m.get("source"), dict) else {}
        there = None
        if src.get("folder"):
            try:
                there = Path(src["folder"]).is_dir() and all((Path(src["folder"]) / f).exists() for f in src.get("files", [])[:50])
            except OSError:
                there = False
        conv = marks.converted(m["id"])
        done = jobs.last_done(m["id"])
        recs.append({"id": m["id"], "name": m["name"], "mouse": m["mouse"], "expt": m["expt"], "group": m["group"], "session": m["session"],
                     "start": m.get("start"), "duration": m["duration"], "created": m["created"],
                     "signal": sum(f.stat().st_size for f in rd.glob("ch*_L*.f32")),
                     "marks_bytes": _size(rd / "marks") if conv else 0,
                     "marks": int(sum(marks.index(m["id"])["counts"].values())) if conv else None,
                     "results": _size(rd / "analysis") + (_size(rd / "verdicts.json") if (rd / "verdicts.json").exists() else 0),
                     "verdicts": events.count_labels(m["id"]) if conv else None,
                     "analysed": done.get("done") if done else None,
                     "source": {"format": src.get("format"), "folder": src.get("folder"), "file": src.get("filename"),
                                "files": len(src.get("files", [])), "there": there}})
    left = _leftovers()
    legacy = _legacy_files()
    try:
        du = shutil.disk_usage(d if d.exists() else d.anchor)
        disk = {"free": du.free, "total": du.total}
    except OSError:
        disk = None
    cfg = config.read()
    prev = cfg.get("previous_data_dir")
    return {"folder": str(d), "chosen_by": config.chosen_by(), "settings_file": str(config.CONFIG), "default": str(config.DEFAULT),
            "synced": any(k in str(d).lower() for k in ("onedrive", "dropbox", "google drive", "icloud")),
            "recordings": recs, "disk": disk,
            "leftovers": {"n": len(left), "bytes": sum(_size(p) for p in left)},
            "old_db": {"bytes": sum(p.stat().st_size for p in legacy), "waiting": [r["mouse"] for r in recs if r["marks"] is None]} if legacy else None,
            "previous": {"folder": prev, "there": Path(prev).is_dir()} if prev else None,
            "busy": any(j["state"] in ("queued", "running") for j in jobs.status().values()),
            "move": dict(_move)}


def open_folder(rec: str | None = None) -> dict:
    p = store.rec_dir(rec) if rec else store.DATA_DIR
    if not p.is_dir():
        raise KeyError(str(p))
    if sys.platform == "win32":
        os.startfile(str(p))  # noqa: S606  (shows the folder in Explorer)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(p)])  # Finder, or the file manager
    return {"ok": True}


def clean(what: str) -> dict:
    freed = 0
    if what == "leftovers":
        now = time.time()
        for p in _leftovers():
            try:
                newest = max((os.path.getmtime(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs), default=p.stat().st_mtime)
            except OSError:
                continue
            if now - newest < OLD_S:
                continue
            freed += _size(p)
            shutil.rmtree(p, ignore_errors=True)
    elif what == "old_db":
        waiting = [m["id"] for m in store.list_recordings() if not marks.converted(m["id"])]
        if waiting:
            raise ValueError("Some recordings have not been converted to the new storage yet")
        for p in _legacy_files():
            freed += p.stat().st_size
            p.unlink()
    else:
        raise ValueError("Unknown clean-up")
    return {"freed": freed}


def convert_all(progress=None) -> int:
    """Bring every recording's marks and verdicts into its own folder (from the old single database)."""
    todo = [m for m in store.list_recordings() if not marks.converted(m["id"])]
    for i, m in enumerate(todo):
        if progress:
            progress(i, len(todo), m["mouse"])
        marks.index(m["id"])
        events.labels(m["id"])
        marks.forget(m["id"])
    for m in store.list_recordings():
        events.labels(m["id"])
    return len(todo)


def _switch(new: Path, old: Path) -> None:
    config.write({"data_dir": str(new), "previous_data_dir": str(old)})
    store.DATA_DIR = new
    marks.forget()
    events.forget()
    quality._mem.clear()


def set_location(path: str, mode: str) -> dict:
    """mode 'move': copy every recording to the new folder, check the copy, then use it (the old folder is left as it is).
    mode 'use': start using the folder as it is (empty, or already holding recordings)."""
    new = Path(str(path).strip().strip('"'))
    old = store.DATA_DIR
    if not new.is_absolute():
        raise ValueError("Give the full path of the folder, for example D:\\Telemetry data")
    if new.resolve() == old.resolve():
        raise ValueError("That is the folder already in use")
    if old.resolve() in new.resolve().parents:
        raise ValueError("Choose a folder outside the current data folder")
    if any(j["state"] in ("queued", "running") for j in jobs.status().values()):
        raise ValueError("An analysis is running. Wait until it has finished")
    if mode not in ("move", "use"):
        raise ValueError("Unknown mode")
    with _lock:
        if _move.get("state") == "running":
            raise ValueError("A move is already running")
        new.mkdir(parents=True, exist_ok=True)
        probe = new / ".write-test"
        probe.write_text("ok")
        probe.unlink()
        if mode == "use":
            _switch(new, old)
            _move.clear()
            _move.update(state="done", to=str(new), mode="use", finished=time.time())
            return dict(_move)
        _move.clear()
        _move.update(state="running", to=str(new), mode="move", frac=0.0, label="Getting ready", started=time.time())
    threading.Thread(target=_run_move, args=(new, old), daemon=True, name="move").start()
    return dict(_move)


def _run_move(new: Path, old: Path) -> None:
    try:
        convert_all(lambda i, n, name: _move.update(label=f"Converting marks of {name} ({i + 1} of {n})", frac=0.2 * i / max(n, 1)))
        recs = store.list_recordings()
        sizes = {m["id"]: _size(store.rec_dir(m["id"])) for m in recs}
        total, done = max(1, sum(sizes.values())), 0
        for m in recs:
            _move.update(label=f"Copying {m['mouse']}", frac=0.2 + 0.8 * done / total)
            src, dst = old / m["id"], new / m["id"]
            if dst.exists():
                if _size(dst) != sizes[m["id"]]:
                    raise ValueError(f"The new folder already holds a different recording with the same id ({m['id']})")
            else:
                tmp = new / (m["id"] + ".copying")
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(src, tmp)
                if _size(tmp) != sizes[m["id"]]:
                    raise OSError(f"The copy of {m['mouse']} is not complete")
                tmp.rename(dst)
            done += sizes[m["id"]]
        if (old / "models").is_dir() and not (new / "models").exists():      # what the program has learned goes along
            shutil.copytree(old / "models", new / "models")
        if (old / "saved_results.json").exists():
            shutil.copy2(old / "saved_results.json", new / "saved_results.json")
        elif marks.list_analyses():
            rows = marks.list_analyses()
            (new / "saved_results.json").write_text(__import__("json").dumps(rows))
        _switch(new, old)
        _move.update(state="done", frac=1.0, label="Done", finished=time.time(), copied=done, recordings=len(recs))
    except Exception as e:  # noqa: BLE001
        _move.update(state="error", label=f"{type(e).__name__}: {e}", finished=time.time())
