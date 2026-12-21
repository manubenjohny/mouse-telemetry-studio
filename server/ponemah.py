"""Reader for DSI Ponemah 6 experiment folders (.PnmWav, .PnmMarks, .PnmResults).

The format is not publicly documented; this was worked out from real files
and checked against Ponemah's own reported intervals. Source files are only
ever opened read-only.

.PnmWav   tag-length-value stream: uint16 tag, uint32 length, payload.
          Channel headers sit between tags 0x138F..0x1390, data blocks
          between 0x1392..0x1393. Samples are int16, scaled linearly from
          (digital min, max) to (physical min, max). Times are .NET ticks
          (100 ns since 0001-01-01).
.PnmMarks SQLite. Table Cycle holds one row per beat: CycleTime (the R
          peak, in ticks) and a blob of 7 int32 sample offsets from R,
          0x80000000 meaning "not marked":
              0 QRS onset   1 QRS end   2 P onset   3 T end (unverified)
              4 P end       5 unknown   6 T peak (unverified)
          Slots 0, 1, 2 and 4 reproduce Ponemah's QR-I, QRS, PR-I and
          PWdth exactly. Slots 3 and 6 are inferred and rarely present.
"""
from __future__ import annotations

import mmap
import sqlite3
import struct
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import marks, store

T_CH_BEGIN, T_CH_END, T_BLK_BEGIN, T_BLK_END = 0x138F, 0x1390, 0x1392, 0x1393
T_CH_ID, T_PERIOD, T_DMIN, T_DMAX, T_PMIN, T_PMAX = 0x13B5, 0x1394, 0x13A1, 0x13A2, 0x13A5, 0x13A6
T_START, T_END, T_DATA, T_SUBJECT, T_FILE_START, T_FILE_END = 0x1395, 0x1396, 0x1397, 0x13B1, 0x13AE, 0x13AF
MAGIC = bytes.fromhex("af5555aa")
NO_MARK = -2147483648
UNITS = {"ECG": "mV", "TEMP": "degC", "ACT": "counts", "BATTV": "V", "RSSI": "dBm"}
DEFAULT_ALGOS = ("ECG", "TEMP", "ACT")
# blob slot -> our label
SLOT_LABEL = {0: "Q", 1: "J", 2: "Pon", 3: "Toff", 6: "T"}


def ticks_to_iso(t: int) -> str:
    return (datetime(1, 1, 1) + timedelta(microseconds=t // 10)).isoformat(sep=" ", timespec="seconds")


def _ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect("file:" + path.as_posix().replace("?", "%3f").replace("#", "%23")
                           + "?mode=ro&immutable=1", uri=True)


def read_header(path: Path) -> dict:
    """Subject name and time span, from the first few kB."""
    with open(path, "rb") as f:
        buf = f.read(4096)
    if buf[:4] != MAGIC:
        raise ValueError(f"{path.name} is not a Ponemah waveform file")
    out, off = {}, 4
    while off + 6 <= len(buf):
        tag, ln = struct.unpack_from("<HI", buf, off)
        v = off + 6
        if tag == T_CH_BEGIN or v + ln > len(buf):
            break
        if tag == T_SUBJECT:
            out["subject"] = buf[v:v + ln].decode("utf-8", "replace")
        elif tag == T_FILE_START:
            out["start"] = struct.unpack_from("<q", buf, v)[0]
        elif tag == T_FILE_END:
            out["end"] = struct.unpack_from("<q", buf, v)[0]
        off = v + ln
    if "subject" not in out or "start" not in out:
        raise ValueError(f"{path.name}: header not understood")
    return out


def parse_wav(m: mmap.mmap) -> tuple[dict, list[dict]]:
    """Returns (channels by id, data blocks)."""
    n, off = len(m), 4
    chans, blocks = {}, []
    ch = blk = None
    while off + 6 <= n:
        tag, ln = struct.unpack_from("<HI", m, off)
        v = off + 6
        if v + ln > n:
            break  # truncated tail (recording interrupted): keep what is complete
        if tag == T_CH_BEGIN:
            ch = {}
        elif tag == T_CH_END and ch is not None:
            if "id" in ch:
                chans[ch["id"]] = ch
            ch = None
        elif tag == T_BLK_BEGIN:
            blk = {}
        elif tag == T_BLK_END and blk is not None:
            if {"id", "start", "off"} <= blk.keys():
                blocks.append(blk)
            blk = None
        elif blk is not None:
            if tag == T_DATA:
                blk["off"], blk["n"] = v, ln // 2
            elif tag == T_CH_ID:
                blk["id"] = struct.unpack_from("<q", m, v)[0]
            elif tag == T_START:
                blk["start"] = struct.unpack_from("<q", m, v)[0]
        elif ch is not None:
            if tag == T_CH_ID:
                ch["id"] = struct.unpack_from("<q", m, v)[0]
            elif tag == T_PERIOD:
                ch["period"] = struct.unpack_from("<q", m, v)[0]
            elif tag in (T_DMIN, T_DMAX):
                ch["dmin" if tag == T_DMIN else "dmax"] = struct.unpack_from("<h", m, v)[0]
            elif tag in (T_PMIN, T_PMAX):
                ch["pmin" if tag == T_PMIN else "pmax"] = struct.unpack_from("<f", m, v)[0]
        off = v + ln
    return chans, blocks


def scan(folder: str) -> dict:
    d = Path(folder.strip().strip('"'))
    if not d.is_dir():
        raise ValueError(f"Folder not found: {d}")
    subj: dict[str, dict] = {}
    for p in sorted(d.glob("*.PnmWav")):
        try:
            h = read_header(p)
        except (ValueError, OSError):
            continue
        s = subj.setdefault(h["subject"], {"subject": h["subject"], "files": [], "start": h["start"], "end": h.get("end", h["start"])})
        s["files"].append(p.name)
        s["start"] = min(s["start"], h["start"])
        s["end"] = max(s["end"], h.get("end", h["start"]))
    out = []
    for s in subj.values():
        mk = list(d.glob(f"*.{glob_escape(s['subject'])}.PnmMarks"))
        have = _existing(d, s["subject"], sorted(s["files"]))
        out.append({"subject": s["subject"], "files": len(s["files"]), "start": ticks_to_iso(s["start"]), "imported": have["id"] if have else None,
                    "hours": round((s["end"] - s["start"]) / 36e9, 2), "has_marks": bool(mk)})
    return {"folder": str(d), "subjects": sorted(out, key=lambda x: x["subject"])}


def _existing(d: Path, subject: str, files: list[str]) -> dict | None:
    """The recording already imported for this animal from these same files in this folder."""
    key = str(d.resolve()).lower()
    return store.find_source(lambda m, src: src.get("format") == "ponemah" and m.get("name") == subject
                             and str(Path(src.get("folder", "")).resolve()).lower() == key and sorted(src.get("files", [])) == files)


def glob_escape(s: str) -> str:
    return "".join(f"[{c}]" if c in "*?[" else c for c in s)


def _channel_labels(d: Path, subject: str) -> dict[int, tuple[str, str]]:
    """channel id -> (label, algorithm) from the results database, if present."""
    for p in d.glob(f"*.{glob_escape(subject)}.PnmResults"):
        try:
            con = _ro(p)
            rows = con.execute("SELECT SubjectChannelId, ChannelLabel, AlgorithmLabel FROM ChannelContextInfo").fetchall()
            con.close()
            return {int(r[0]): (r[1], r[2]) for r in rows}
        except sqlite3.Error:
            pass
    return {}


def import_subject(folder: str, subject: str, with_marks: bool = True, all_channels: bool = False) -> dict:
    d = Path(folder.strip().strip('"'))
    files = []
    for p in sorted(d.glob("*.PnmWav")):
        try:
            h = read_header(p)
        except (ValueError, OSError):
            continue
        if h["subject"] == subject:
            files.append((h["start"], p))
    if not files:
        raise ValueError(f"No waveform files for subject '{subject}' in {d}")
    files.sort()
    have = _existing(d, subject, sorted(p.name for _, p in files))
    if have:                                     # same animal, same files: open what is there, do not copy it again
        return dict(have, already=True)
    t0 = files[0][0]
    labels = _channel_labels(d, subject)

    handles, parsed = [], []
    try:
        for _, p in files:
            f = open(p, "rb")
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            handles.append((f, m))
            parsed.append((m, *parse_wav(m)))

        chans = {}
        for _, cs, _ in parsed:
            for cid, c in cs.items():
                chans.setdefault(cid, c)
        ids = []
        for cid in sorted(chans):
            c = chans[cid]
            if not {"period", "dmin", "dmax", "pmin", "pmax"} <= c.keys() or c["period"] <= 0:
                continue
            label, algo = labels.get(cid, (f"ch{cid}", ""))
            c["label"], c["algo"] = label, algo
            if all_channels or not labels or algo in DEFAULT_ALGOS:
                ids.append(cid)
        if not ids:
            raise ValueError("No usable channels found")

        w = store.Writer(subject, [{"name": chans[c]["label"], "unit": UNITS.get(chans[c]["algo"], ""),
                                    "fs": 1e7 / chans[c]["period"]} for c in ids], start=ticks_to_iso(t0))
        try:
            gaps = 0
            for j, cid in enumerate(ids):
                c = chans[cid]
                scale = (c["pmax"] - c["pmin"]) / ((c["dmax"] - c["dmin"]) or 1)
                cursor = 0  # next sample index to write
                for m, _, blocks in parsed:
                    for b in sorted((b for b in blocks if b["id"] == cid), key=lambda b: b["start"]):
                        i = int(round((b["start"] - t0) / c["period"]))
                        x = np.frombuffer(m[b["off"]: b["off"] + 2 * b["n"]], dtype="<i2")  # copy, so the file can close
                        if i > cursor:      # telemetry dropout: keep the time base honest
                            w.append(j, np.full(i - cursor, np.nan, np.float32))
                            gaps += 1
                            cursor = i
                        elif i < cursor:    # overlap between files: drop the repeated part
                            x = x[cursor - i:]
                        if x.size:
                            w.append(j, (x.astype(np.float32) - c["dmin"]) * scale + c["pmin"])
                            cursor += x.size
            meta = w.finalize()
        except Exception:
            w.abort()
            raise
    finally:
        for f, m in handles:
            m.close()
            f.close()

    meta.update(expt=d.name, mouse=subject, group="", session=(meta.get("start") or "")[:10])
    meta["source"] = {"format": "ponemah", "folder": str(d), "files": [p.name for _, p in files], "gaps": gaps}
    n_marks = 0
    if with_marks:
        ecg = next((c for c in ids if chans[c]["algo"] == "ECG"), ids[0])
        n_marks = _import_marks(d, subject, meta["id"], ecg, t0, meta["duration"])
    meta["source"]["marks"] = n_marks
    (store.rec_dir(meta["id"]) / "meta.json").write_text(__import__("json").dumps(meta))
    return meta


def _import_marks(d: Path, subject: str, rec: str, ecg_id: int, t0: int, duration: float) -> int:
    total = 0
    for p in d.glob(f"*.{glob_escape(subject)}.PnmMarks"):
        con = _ro(p)
        try:
            ctx = con.execute("SELECT ChannelContextId, TicksPerSample FROM ChannelContextInfo WHERE SubjectChannelId=?",
                              (ecg_id,)).fetchone()
            if not ctx:
                continue
            rows = con.execute("SELECT CycleTime, Marks FROM Cycle WHERE ChannelContextId=? AND length(Marks)=28 "
                               "ORDER BY CycleTime", (ctx[0],)).fetchall()
        finally:
            con.close()
        if not rows:
            continue
        r = (np.array([x[0] for x in rows], dtype=np.int64) - t0) / 1e7
        a = np.frombuffer(b"".join(x[1] for x in rows), dtype="<i4").reshape(-1, 7)
        dt = ctx[1] / 1e7
        ok = (r >= 0) & (r <= duration)
        total += marks.bulk_add(rec, r[ok], "R", "ponemah")
        for slot, label in SLOT_LABEL.items():
            sel = ok & (a[:, slot] != NO_MARK)
            total += marks.bulk_add(rec, r[sel] + a[sel, slot] * dt, label, "ponemah")
        break
    return total


def restore_marks(rec: str) -> int:
    """Re-read Ponemah's marks for an already imported recording (if it has none)."""
    meta = store.get_meta(rec)
    src = meta.get("source") or {}
    if src.get("format") != "ponemah":
        return 0
    if any(v["ponemah"] for v in marks.stats(rec).values()):
        return 0
    d = Path(src["folder"])
    t0 = read_header(d / sorted(src["files"])[0])["start"]
    labels = _channel_labels(d, meta["name"])
    ecg = next((cid for cid, (_, algo) in labels.items() if algo == "ECG"), None)
    if ecg is None:
        return 0
    return _import_marks(d, meta["name"], rec, ecg, t0, meta["duration"])
