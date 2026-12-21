"""File importers. Each streams a file on disk into the store.

Supported so far:
  .edf            European Data Format (16-bit), per-channel sample rates
  .csv .txt .tsv  delimited text; optional header row; if the first column
                  increases steadily it is treated as time (s) and sets fs
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import store


def import_file(path: Path, name: str, fs_hint: float | None = None) -> dict:
    ext = Path(name).suffix.lower()
    if ext == ".edf":
        return _import_edf(path, name)
    if ext in (".csv", ".txt", ".tsv", ".asc"):
        return _import_text(path, name, fs_hint)
    raise ValueError(f"Unsupported file type '{ext}'. Supported: .edf, .csv, .txt, .tsv")


def _import_edf(path: Path, name: str) -> dict:
    with open(path, "rb") as f:
        h = f.read(256)
        if len(h) < 256 or h[:1] != b"0":
            raise ValueError("Not a 16-bit EDF file")
        date, tm = h[168:176].decode("ascii", "replace"), h[176:184].decode("ascii", "replace")
        hdr_bytes = int(h[184:192])
        n_rec = int(h[236:244])
        rec_dur = float(h[244:252])
        ns = int(h[252:256])
        sh = f.read(ns * 256)

    def field(off: int, width: int) -> list[str]:
        base = off * ns
        return [sh[base + i * width: base + (i + 1) * width].decode("ascii", "replace").strip()
                for i in range(ns)]

    labels = field(0, 16)
    units = [sh[ns * 96 + i * 8: ns * 96 + (i + 1) * 8].decode("ascii", "replace").strip() for i in range(ns)]
    nums = lambda start: [float(sh[ns * start + i * 8: ns * start + (i + 1) * 8]) for i in range(ns)]
    pmin, pmax, dmin, dmax = nums(104), nums(112), nums(120), nums(128)
    spr = [int(sh[ns * 216 + i * 8: ns * 216 + (i + 1) * 8]) for i in range(ns)]

    rec_len = sum(spr)
    size = path.stat().st_size
    if n_rec < 0:  # unknown record count: derive from file size
        n_rec = (size - hdr_bytes) // (rec_len * 2)
    n_rec = min(n_rec, (size - hdr_bytes) // (rec_len * 2))
    if n_rec <= 0 or rec_dur <= 0:
        raise ValueError("EDF file contains no data records")

    keep = [i for i in range(ns) if "annotation" not in labels[i].lower()]
    w = store.Writer(name, [{"name": labels[i] or f"ch{i}", "unit": units[i], "fs": spr[i] / rec_dur}
                            for i in keep], start=f"{date} {tm}")
    try:
        data = np.memmap(path, dtype="<i2", mode="r", offset=hdr_bytes, shape=(n_rec, rec_len))
        offs = np.concatenate([[0], np.cumsum(spr)])
        step = max(1, 4_000_000 // rec_len)
        for a in range(0, n_rec, step):
            blk = np.asarray(data[a:a + step])
            for j, i in enumerate(keep):
                scale = (pmax[i] - pmin[i]) / ((dmax[i] - dmin[i]) or 1.0)
                x = (blk[:, offs[i]:offs[i + 1]].astype(np.float32) - dmin[i]) * scale + pmin[i]
                w.append(j, x.reshape(-1))
        return w.finalize()
    except Exception:
        w.abort()
        raise


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _import_text(path: Path, name: str, fs_hint: float | None) -> dict:
    # sniff delimiter and header from the first lines
    with open(path, "r", errors="replace") as f:
        head = [f.readline() for _ in range(200)]
    head = [ln for ln in head if ln.strip()]
    if not head:
        raise ValueError("File is empty")
    delim = max([",", "\t", ";", " "], key=lambda d: head[-1].count(d))
    split = (lambda s: s.split()) if delim == " " else (lambda s: s.strip().split(delim))
    ncol = len(split(head[-1]))
    skip = 0
    for ln in head:
        parts = split(ln)
        if len(parts) == ncol and all(_is_number(p) for p in parts):
            break
        skip += 1
    names = None
    if skip:
        cand = split(head[skip - 1])
        if len(cand) == ncol:
            names = [c.strip().strip('"') for c in cand]

    arr = np.loadtxt(path, delimiter=None if delim == " " else delim, skiprows=skip,
                     dtype=np.float64, ndmin=2, comments=None)
    if arr.shape[0] < 2:
        raise ValueError("Not enough rows of numeric data")

    cols = list(range(arr.shape[1]))
    fs = fs_hint
    first = arr[:, 0]
    d = np.diff(first[: min(len(first), 100_000)])
    if arr.shape[1] > 1 and np.all(d > 0) and np.std(d) < 0.05 * np.mean(d):
        dt = float(np.median(d))
        # time column in seconds, or milliseconds if the step looks like >= 0.1
        fs = fs or (1.0 / dt if dt < 0.1 else 1000.0 / dt)
        cols = cols[1:]
    fs = fs or 1000.0
    w = store.Writer(name, [{"name": (names[i] if names else f"ch{i}"), "unit": "", "fs": fs} for i in cols])
    try:
        for j, i in enumerate(cols):
            w.append(j, arr[:, i])
        return w.finalize()
    except Exception:
        w.abort()
        raise
