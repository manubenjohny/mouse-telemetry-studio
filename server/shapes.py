"""Beat shapes: every beat of a recording sorted into groups of look-alike beats, without being told anything.

Each beat's QRS (30 ms before the R peak to 60 ms after) is scaled to its own height, so that only the
shape counts. A beat that looks like the median of the 300 beats around it is a "usual" beat (the usual
shape drifts slowly with posture and heart rate, which is not of interest). The unusual beats are reduced
to their main ways of varying (principal components) and grouped (k-means); groups whose average shapes
are nearly identical are joined. For each group the program reports how many beats it holds, how early
they come, how many lie in noisy stretches and where to find examples. A person can name a group
(normal, ectopic, artefact, ...): those names are labels the program can learn from later.

Stored in <recording>/analysis/shapes.json (summary) and shapes_beats.npz (the group of every beat).
"""
from __future__ import annotations

import json
import time

import numpy as np
from scipy.ndimage import median_filter

from . import marks, quality, store

ALGO = 3
PRE, POST = 0.030, 0.060
SAMPLE = 30000
BLOCK = 300             # beats whose median is "the usual beat here"
USUAL = 0.90            # likeness to the usual beat at or above this: a usual beat
K0 = 12                 # groups of unusual beats to start from, before look-alikes are joined
JOIN = 0.95             # average shapes more alike than this are one group
MIN_N = 5               # smaller groups are put together as "other"
EXAMPLES = 40
KINDS = ("", "normal", "ectopic", "artefact", "other")


def _file(rec: str, name: str = "shapes.json"):
    return store.rec_dir(rec) / "analysis" / name


def _key(rec: str) -> list:
    c = marks.index(rec)["counts"]
    return [ALGO] + [int(c.get(f"R_{s}", 0)) for s in marks.SOURCES]


def windows(x, fs: float, R: np.ndarray, pre: float = PRE, post: float = POST) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beat windows scaled to unit height. Returns (windows, height of each beat, which beats could be read)."""
    a, b = int(pre * fs), int(post * fs)
    ri = np.round(R * fs).astype(np.int64)
    ok = (ri - a >= 0) & (ri + b < len(x))
    W = np.full((R.size, a + b + 1), np.nan, np.float32)
    off = np.arange(-a, b + 1)
    for s in range(0, R.size, 50000):
        k = np.flatnonzero(ok[s:s + 50000]) + s
        if k.size:
            lo, hi = int(ri[k[0]] - a), int(ri[k[-1]] + b + 1)
            seg = np.asarray(x[lo:hi], dtype=np.float32)
            W[k] = seg[(ri[k] - lo)[:, None] + off[None, :]]
    ok &= np.isfinite(W).all(axis=1)
    W[~ok] = 0
    W -= np.median(W, axis=1, keepdims=True)
    h = np.abs(W[:, a - int(0.005 * fs):a + int(0.005 * fs) + 1]).max(axis=1)
    ok &= h > 0
    W /= np.where(h > 0, h, 1)[:, None]
    return W, h, ok


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def compute(rec: str) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    meta = store.get_meta(rec)
    ch = quality.ecg_channel(meta)
    fs = meta["channels"][ch]["fs"]
    if fs < 200:
        raise ValueError("No ECG channel in this recording")
    R = marks.merged_r(rec)
    if R.size < 200:
        raise ValueError("Find the beats first (Analyse): fewer than 200 R peaks are marked")
    x = store.raw(rec, ch, meta)
    W, h, ok = windows(x, fs, R)
    rr = np.diff(R, prepend=np.nan)
    med = median_filter(np.nan_to_num(rr, nan=np.nanmedian(rr)), size=21, mode="nearest")
    early = rr / med                                   # under 1: the beat came sooner than those around it
    hmed = median_filter(h, size=101, mode="nearest")
    size = h / np.where(hmed > 0, hmed, 1)
    noisy = quality.inside(rec, R) if quality.get(rec) else np.zeros(R.size, bool)
    idx = np.flatnonzero(ok)
    # 1. the usual beat drifts slowly (posture, heart rate), so each beat is compared with the median of
    #    the beats around it; beats like their neighbours are the "usual" group
    local = np.zeros(R.size, np.float32)
    for s in range(0, idx.size, BLOCK):
        k = idx[s:s + BLOCK]
        tpl = np.median(W[k], axis=0)
        A, t = W[k] - W[k].mean(axis=1, keepdims=True), tpl - tpl.mean()
        den = np.sqrt((A * A).sum(axis=1) * (t * t).sum())
        local[k] = np.where(den > 0, (A @ t) / np.where(den > 0, den, 1), 0)
    odd = idx[local[idx] < USUAL]
    lab = np.full(R.size, -1, np.int16)
    lab[idx] = 0
    # 2. only the unusual beats are grouped by shape
    if odd.size >= 20:
        rng = np.random.default_rng(0)
        pick = odd if odd.size <= SAMPLE else np.sort(rng.choice(odd, SAMPLE, replace=False))
        pca = PCA(n_components=min(8, W.shape[1] - 1, pick.size - 1), random_state=0).fit(W[pick])
        km = KMeans(n_clusters=min(K0, max(2, pick.size // 10)), n_init=4, random_state=0).fit(pca.transform(W[pick]))
        cen = pca.inverse_transform(km.cluster_centers_)
        cnt = np.bincount(km.labels_, minlength=cen.shape[0])
        grp = list(range(cen.shape[0]))
        for i in np.argsort(-cnt):                     # join groups whose average shapes are nearly the same
            for j in np.argsort(-cnt):
                if grp[i] == i and grp[j] == j and j != i and cnt[j] <= cnt[i] and _corr(cen[i], cen[j]) >= JOIN:
                    grp[j] = i
        for j in range(len(grp)):
            while grp[grp[j]] != grp[j]:
                grp[j] = grp[grp[j]]
        C = km.cluster_centers_
        raw = np.empty(odd.size, int)
        for s in range(0, odd.size, 100000):
            z = pca.transform(W[odd[s:s + 100000]])
            raw[s:s + 100000] = np.asarray(grp)[np.argmin((z * z).sum(axis=1)[:, None] - 2 * z @ C.T + (C * C).sum(axis=1)[None, :], axis=1)]
        ids, n = np.unique(raw, return_counts=True)
        keep = [int(i) for i in ids[np.argsort(-n)] if n[ids == i][0] >= MIN_N]
        for k, old in enumerate(keep):
            lab[odd[raw == old]] = k + 1
        rest = ~np.isin(raw, keep)
        other = len(keep) + 1 if rest.any() else None
        if other:
            lab[odd[rest]] = other
        order = [0] + keep
    else:
        order, other = [0], None
    hours = max(1, int(np.ceil(meta["duration"] / 3600.0)))
    groups, main = [], None
    for g in range(len(order) + (1 if other is not None else 0)):
        k = np.flatnonzero(lab == g)
        mean = W[k].mean(axis=0) if k.size < 20000 else W[k[np.linspace(0, k.size - 1, 20000).astype(int)]].mean(axis=0)
        if main is None:
            main = mean
        like = _corr(mean, main)
        e = float(np.nanmedian(early[k]))
        nz = float(noisy[k].mean())
        if g == 0:
            guess = "normal"
        elif g == other:
            guess = "other"
        elif nz >= 0.4:
            guess = "artefact"
        elif e < 0.88 and like < 0.95:
            guess = "early"               # comes early and looks different: an ectopic beat, or a burst of interference
        else:
            guess = ""
        ex = k if k.size <= EXAMPLES else k[np.linspace(0, k.size - 1, EXAMPLES).astype(int)]
        groups.append({"id": g, "n": int(k.size), "share": round(k.size / idx.size, 6), "rest": g == other,
                       "mean": [round(float(v), 4) for v in mean], "sd": [round(float(v), 4) for v in W[k[:20000]].std(axis=0)],
                       "like": round(like, 3), "early": round(e, 3), "size": round(float(np.median(size[k])), 3),
                       "noisy": round(nz, 3), "guess": guess, "name": "",
                       "hours": np.bincount(np.minimum((R[k] // 3600).astype(int), hours - 1), minlength=hours).tolist(),
                       "examples": [round(float(t), 4) for t in R[ex]]})
    d = _file(rec).parent
    d.mkdir(parents=True, exist_ok=True)
    old = get(rec, stale=True)
    if old:                                            # names given before are kept for the groups that look the same
        for g in groups:
            best = max(old["groups"], key=lambda o: _corr(np.asarray(o["mean"]), np.asarray(g["mean"])) if len(o["mean"]) == len(g["mean"]) else -1)
            if best.get("name") and len(best["mean"]) == len(g["mean"]) and _corr(np.asarray(best["mean"]), np.asarray(g["mean"])) >= 0.97:
                g["name"] = best["name"]
    np.savez(d / "shapes_beats.tmp.npz", R=R, group=lab)
    store.swap((d / "shapes_beats.tmp.npz"), d / "shapes_beats.npz")
    out = {"key": _key(rec), "computed": time.time(), "beats": int(idx.size), "unread": int(R.size - idx.size),
           "ms": [round(-PRE * 1000, 1), round(POST * 1000, 1)], "fs": fs, "groups": groups}
    tmp = _file(rec).with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    store.swap(tmp, _file(rec))
    return out


def get(rec: str, stale: bool = False) -> dict | None:
    try:
        got = json.loads(_file(rec).read_text())
    except (OSError, ValueError):
        return None
    if got.get("key") != _key(rec):
        if not stale:
            return None
        got["stale"] = True
    return got


def beats(rec: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(R times, group of each) as last worked out."""
    try:
        z = np.load(_file(rec, "shapes_beats.npz"))
        return z["R"], z["group"]
    except (OSError, ValueError, KeyError):
        return None


def name(rec: str, group: int, kind: str) -> dict:
    if kind not in KINDS:
        raise ValueError("Unknown name")
    got = get(rec, stale=True)
    if not got:
        raise KeyError(rec)
    for g in got["groups"]:
        if g["id"] == group:
            g["name"] = kind
    stale = got.pop("stale", None)
    tmp = _file(rec).with_suffix(".tmp")
    tmp.write_text(json.dumps(got))
    store.swap(tmp, _file(rec))
    return {"ok": True, "stale": bool(stale)}


def more(rec: str, group: int, n: int = 40, seed: int = 0) -> list[float]:
    """Other examples of a group, picked at random."""
    b = beats(rec)
    if b is None:
        return []
    k = np.flatnonzero(b[1] == group)
    if k.size > n:
        k = np.sort(np.random.default_rng(seed).choice(k, n, replace=False))
    return [round(float(t), 4) for t in b[0][k]]
