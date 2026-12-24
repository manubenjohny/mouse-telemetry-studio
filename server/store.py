"""Signal storage: raw float32 files plus a min/max zoom pyramid per channel.

Each recording lives in data/<id>/ :
    meta.json
    ch<i>_L0.f32   raw samples, float32
    ch<i>_L<k>.f32 (min, max) pairs, each covering FACTOR**k raw samples

Any view, however wide, is answered by reading about one value pair per
screen pixel from the right pyramid level, so cost does not grow with
recording length.
"""
from __future__ import annotations

import json
import math
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

from . import config  # noqa: E402

DATA_DIR = config.data_dir()


def swap(tmp, dst) -> None:
    """Put a freshly written file in place of the old one. A cloud-sync program or virus scanner can hold
    the old file for a moment (Windows then refuses the swap), so this waits and tries again."""
    import time as _t
    for wait in (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0):
        _t.sleep(wait)
        try:
            Path(tmp).replace(dst)
            return
        except PermissionError:
            continue
    Path(tmp).replace(dst)
FACTOR = 8
CHUNK = 1 << 22  # raw samples per processing chunk (multiple of FACTOR)


def rec_dir(rec_id: str) -> Path:
    if not rec_id.isalnum():
        raise KeyError(rec_id)
    return DATA_DIR / rec_id


class Writer:
    """Streams channel data to disk, then builds pyramids on finalize()."""

    def __init__(self, name: str, channels: list[dict], start: str | None = None):
        self.id = uuid.uuid4().hex[:12]
        self.dir = DATA_DIR / self.id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.name = name
        self.start = start
        self.channels = [dict(c, n=0) for c in channels]  # name, unit, fs
        self._files = [open(self.dir / f"ch{i}_L0.f32", "wb") for i in range(len(channels))]

    def append(self, ch: int, data: np.ndarray) -> None:
        a = np.ascontiguousarray(data, dtype=np.float32)
        a.tofile(self._files[ch])
        self.channels[ch]["n"] += a.size

    def abort(self) -> None:
        for f in self._files:
            f.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def finalize(self) -> dict:
        for f in self._files:
            f.close()
        for i, c in enumerate(self.channels):
            c["levels"], c["lo"], c["hi"] = _build_pyramid(self.dir, i, c["n"])
        meta = {
            "id": self.id,
            "name": self.name,
            "start": self.start,
            "created": time.time(),
            "duration": max((c["n"] / c["fs"] for c in self.channels), default=0.0),
            "channels": self.channels,
        }
        (self.dir / "meta.json").write_text(json.dumps(meta))
        return meta


def _build_pyramid(d: Path, ch: int, n: int) -> tuple[int, float, float]:
    """Build levels 1..K. Returns (K, global min, global max)."""
    if n == 0:
        return 0, 0.0, 0.0
    raw = np.memmap(d / f"ch{ch}_L0.f32", dtype=np.float32, mode="r", shape=(n,))
    lo, hi = math.inf, -math.inf
    level = 0
    count = n
    # level 1 comes from raw; higher levels from the previous level
    prev = None
    while count > 1024:
        level += 1
        out_n = math.ceil(count / FACTOR)
        with open(d / f"ch{ch}_L{level}.f32", "wb") as f:
            for a in range(0, count, CHUNK):
                b = min(a + CHUNK, count)
                if prev is None:
                    mn = mx = np.nan_to_num(np.asarray(raw[a:b]), nan=0.0, posinf=0.0, neginf=0.0)
                else:
                    mn, mx = np.asarray(prev[a:b, 0]), np.asarray(prev[a:b, 1])
                pad = (-len(mn)) % FACTOR
                if pad:
                    mn = np.concatenate([mn, np.full(pad, mn[-1], np.float32)])
                    mx = np.concatenate([mx, np.full(pad, mx[-1], np.float32)])
                mn = mn.reshape(-1, FACTOR).min(axis=1)
                mx = mx.reshape(-1, FACTOR).max(axis=1)
                if prev is None:
                    lo, hi = min(lo, float(mn.min())), max(hi, float(mx.max()))
                np.stack([mn, mx], axis=1).astype(np.float32).tofile(f)
        prev = np.memmap(d / f"ch{ch}_L{level}.f32", dtype=np.float32, mode="r", shape=(out_n, 2))
        count = out_n
    if level == 0:
        lo, hi = float(np.nanmin(raw)), float(np.nanmax(raw))
    return level, lo, hi


# ---- the library: every recording belongs to an experiment and a mouse; a mouse has a group ----
#   project > experiment > mouse (in a group, e.g. WT / KO / treated) > one or more recordings (sessions)
# A project is a property of the experiment: every recording of an experiment carries the same project name.
INFO = ("project", "expt", "mouse", "group", "session")


def with_info(m: dict) -> dict:
    """Fill in the library fields a recording does not have yet with sensible defaults."""
    src = m.get("source") if isinstance(m.get("source"), dict) else {}
    m.setdefault("expt", Path(src["folder"]).name if src.get("folder") else "Unsorted")
    m.setdefault("mouse", m.get("name") or "?")
    m.setdefault("project", "")
    m.setdefault("group", "")
    m.setdefault("session", (m.get("start") or "")[:10])
    return m


def list_recordings() -> list[dict]:
    out = []
    if DATA_DIR.exists():
        for p in DATA_DIR.iterdir():
            m = p / "meta.json"
            if m.exists():
                try:
                    out.append(with_info(json.loads(m.read_text())))
                except (ValueError, OSError):
                    continue                     # still being written by an import
    return sorted(out, key=lambda m: (m["expt"].lower(), m["group"].lower(), m["mouse"].lower(), m.get("start") or "", m["created"]))


def set_info(rec_id: str, fields: dict) -> dict:
    """Change experiment / mouse / group / session (and name). A group belongs to the mouse, so it is
    applied to all of that mouse's recordings in the experiment."""
    m = with_info(get_meta(rec_id))
    was = m["expt"]
    for k in INFO + ("name",):
        if k in fields and fields[k] is not None:
            v = str(fields[k]).strip()[:80]
            if k in ("expt", "mouse", "name") and not v:
                raise ValueError(f"{k} cannot be empty")
            m[k] = v
    others = [o for o in list_recordings() if o["id"] != rec_id and o["expt"] == m["expt"]]
    if fields.get("project") is None and m["expt"] != was and others:
        m["project"] = others[0]["project"]           # moved into another experiment: it is in that experiment's project
    (rec_dir(rec_id) / "meta.json").write_text(json.dumps(m))
    if fields.get("project") is not None:              # the whole experiment goes with it
        for o in others:
            if o["project"] != m["project"]:
                o["project"] = m["project"]
                (rec_dir(o["id"]) / "meta.json").write_text(json.dumps(o))
    if "group" in fields:
        for o in list_recordings():
            if o["id"] != rec_id and o["expt"] == m["expt"] and o["mouse"] == m["mouse"] and o["group"] != m["group"]:
                o["group"] = m["group"]
                (rec_dir(o["id"]) / "meta.json").write_text(json.dumps(o))
    return m


def find_source(match) -> dict | None:
    """The recording already made from the same source files, if any (so nothing is imported twice)."""
    for m in list_recordings():
        src = m.get("source")
        if isinstance(src, dict) and match(m, src):
            return m
    return None


def get_meta(rec_id: str) -> dict:
    p = rec_dir(rec_id) / "meta.json"
    if not p.exists():
        raise KeyError(rec_id)
    return json.loads(p.read_text())


def delete_recording(rec_id: str) -> None:
    shutil.rmtree(rec_dir(rec_id), ignore_errors=True)


def raw(rec_id: str, ch: int, meta: dict | None = None) -> np.memmap:
    meta = meta or get_meta(rec_id)
    n = meta["channels"][ch]["n"]
    return np.memmap(rec_dir(rec_id) / f"ch{ch}_L0.f32", dtype=np.float32, mode="r", shape=(n,))


def window(rec_id: str, ch: int, t0: float, t1: float, px: int) -> tuple[str, float, float, np.ndarray]:
    """Return (kind, start_time, seconds_per_column, float32 data).

    kind 'raw'    -> one value per column
    kind 'minmax' -> interleaved (min, max) per column
    """
    meta = get_meta(rec_id)
    c = meta["channels"][ch]
    fs, n = c["fs"], c["n"]
    px = max(16, min(int(px), 8192))
    s0 = max(0, min(n, math.floor(t0 * fs)))
    s1 = max(0, min(n, math.ceil(t1 * fs) + 1))
    span = s1 - s0
    empty = np.zeros(0, np.float32)
    if span <= 0:
        return "raw", s0 / fs, 1 / fs, empty
    d = rec_dir(rec_id)
    if span <= 2 * px:
        return "raw", s0 / fs, 1 / fs, np.asarray(raw(rec_id, ch, meta)[s0:s1])

    k = min(c["levels"], int(math.log(span / px, FACTOR)))
    size = FACTOR**k
    b0, b1 = s0 // size, math.ceil(s1 / size)
    if k == 0:
        blk = np.asarray(raw(rec_id, ch, meta)[b0:b1])
        mn = mx = blk
    else:
        ln = math.ceil(n / FACTOR)
        for _ in range(k - 1):
            ln = math.ceil(ln / FACTOR)
        lv = np.memmap(d / f"ch{ch}_L{k}.f32", dtype=np.float32, mode="r", shape=(ln, 2))
        b1 = min(b1, ln)
        mn, mx = np.asarray(lv[b0:b1, 0]), np.asarray(lv[b0:b1, 1])
    g = max(1, len(mn) // px)
    if g > 1:
        pad = (-len(mn)) % g
        if pad:
            mn = np.concatenate([mn, np.full(pad, mn[-1], np.float32)])
            mx = np.concatenate([mx, np.full(pad, mx[-1], np.float32)])
        mn = mn.reshape(-1, g).min(axis=1)
        mx = mx.reshape(-1, g).max(axis=1)
    out = np.empty(len(mn) * 2, np.float32)
    out[0::2], out[1::2] = mn, mx
    return "minmax", b0 * size / fs, size * g / fs, out
