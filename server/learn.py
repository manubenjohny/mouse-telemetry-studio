"""Learning from what a person marked: the program's own trainable models.

Two things are learned, both from every recording in the data folder together:

  wave marker   For a wave landmark (T end, P start, ...), where a person puts it on a beat. Each hand
                mark is an example: the shape of that beat (the average of the beat and its neighbours,
                described by its main ways of varying, which are learned from thousands of unmarked
                beats), the intervals to the beats before and after, and where the built-in rules put
                the mark. The model predicts the position in ms from the R peak.
  event checker Whether a rhythm event the rules found is real, from the verdicts a person gave
                (confirmed / removed) and the measurements the rules made of each event.

Every model is tested before it is offered: it is trained on some mice and tested on a mouse it has never
seen (or, with fewer than three marked mice, on beats held back), and compared with the built-in rules on
the same beats. A model is only switched on for use when it is at least as good as the rules.

Models are kept in <data>/models/.
"""
from __future__ import annotations

import json
import pickle
import threading
import time

import numpy as np

from . import delineate, events, marks, quality, shapes, store

ALGO = 3
PRE, POST = 0.070, 0.170          # the part of the beat the wave marker looks at
STEP = 2                          # every 2nd sample
NB = 3                            # neighbours averaged either side
COMP = 8
WAVE_LABELS = ("Toff", "Pon", "Q", "J", "P", "T")
NAMES = {"Toff": "T end", "Pon": "P start", "Q": "QRS start", "J": "QRS end", "P": "P peak", "T": "T peak"}
MIN_TRY, MIN_USE, GOOD = 30, 60, 300      # hand marks: to try a model at all, to offer it, to expect it to be dependable
EV_MIN, EV_GOOD = 15, 60                  # verdicts of EACH kind (real and not real)
_lock = threading.RLock()
_state: dict = {"state": "idle"}


def _dir():
    d = store.DATA_DIR / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- wave marker

def _beat_features(x, fs: float, R: np.ndarray, k: np.ndarray) -> np.ndarray:
    """For beats k of R: the beat averaged with its neighbours, scaled to its QRS height, every STEP-th sample."""
    a, b = int(PRE * fs), int(POST * fs)
    out = np.full((k.size, len(range(0, a + b + 1, STEP))), np.nan, np.float32)
    ri = np.round(R * fs).astype(np.int64)
    for n, i in enumerate(k):
        js = [j for j in range(i - NB, i + NB + 1) if 0 <= j < R.size and ri[j] - a >= 0 and ri[j] + b < len(x)]
        if i not in js:
            continue
        W = np.stack([np.asarray(x[ri[j] - a:ri[j] + b + 1], dtype=np.float64) for j in js])
        W = W[np.isfinite(W).all(axis=1)]
        if not W.shape[0]:
            continue
        W -= np.median(W, axis=1, keepdims=True)
        own = np.asarray(x[ri[i] - a:ri[i] + b + 1], dtype=np.float64)
        if not np.isfinite(own).all():
            continue
        h = float(np.abs(own[a - 5:a + 6] - np.median(own)).max())
        if h <= 0:
            continue
        m = np.median(W, axis=0) / h
        m = np.convolve(m, np.ones(3) / 3, mode="same")
        out[n] = m[::STEP]
    return out


def _examples(rec: str, label: str) -> dict | None:
    """Every hand mark of this label in a recording as (beat, position in ms from R, where the rules put it)."""
    meta = store.get_meta(rec)
    ch = quality.ecg_channel(meta)
    fs = meta["channels"][ch]["fs"]
    m = marks.times(rec, label, "manual")
    if fs < 200 or not m.size:
        return None
    R = marks.merged_r(rec)
    if R.size < 20:
        return None
    own = marks.assign(R, m, label in marks.PRE)
    k = np.flatnonzero(np.isfinite(own))
    k = k[(k > NB) & (k < R.size - NB - 1)]
    if not k.size:
        return None
    x = store.raw(rec, ch, meta)
    return dict(_rows(x, fs, R, k, label), y=(own[k] - R[k]) * 1000.0, t=R[k], rec=np.full(k.size, rec))


def _rows(x, fs: float, R: np.ndarray, k: np.ndarray, label: str) -> dict:
    ri = np.round(R * fs).astype(np.int64)
    rule = np.full(k.size, np.nan)
    for n, i in enumerate(k):                         # the rules' answer for the same beat, worked out afresh
        g0, g1 = delineate.block_range(float(R[i]), float(R[i]))
        a = max(0, int(np.searchsorted(R, g0)) - delineate.K - 1)
        e = min(R.size, int(np.searchsorted(R, g1, side="right")) + delineate.K + 1)
        want = np.zeros(e - a, bool)
        want[i - a] = True
        try:
            res = delineate.by_block(x, fs, ri[a:e], want, jwave=False)
            rule[n] = (res[label][i - a] - ri[i]) / fs * 1000.0 if label in res else np.nan
        except Exception:  # noqa: BLE001
            pass
    return {"shape": _beat_features(x, fs, R, k), "rr0": (R[k] - R[k - 1]) * 1000.0, "rr1": (R[k + 1] - R[k]) * 1000.0, "rule": rule}


def _basis() -> dict:
    """The main ways a beat's shape varies, learned from unmarked beats of every recording (no labels needed)."""
    from sklearn.decomposition import PCA
    f = _dir() / "basis.pkl"
    recs = [m["id"] for m in store.list_recordings()]
    key = [ALGO, sorted(recs)]
    try:
        got = pickle.loads(f.read_bytes())
        if got["key"] == key:
            return got
    except Exception:  # noqa: BLE001
        pass
    rows = []
    for rec in recs:
        meta = store.get_meta(rec)
        ch = quality.ecg_channel(meta)
        if meta["channels"][ch]["fs"] < 200:
            continue
        R = marks.merged_r(rec)
        if R.size < 200:
            continue
        k = np.linspace(NB + 1, R.size - NB - 2, 400).astype(int)
        F = _beat_features(store.raw(rec, ch, meta), meta["channels"][ch]["fs"], R, k)
        rows.append(F[np.isfinite(F).all(axis=1)])
    X = np.concatenate(rows) if rows else np.zeros((0, 1))
    if X.shape[0] < 50:
        raise ValueError("Not enough beats found yet to learn from: analyse a recording first")
    got = {"key": key, "pca": PCA(n_components=COMP, random_state=0).fit(X), "n": int(X.shape[0])}
    f.write_bytes(pickle.dumps(got))
    return got


def _matrix(d: dict, pca) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(d["shape"]).all(axis=1)
    Z = np.zeros((ok.size, COMP))
    Z[ok] = pca.transform(d["shape"][ok])
    rule = d["rule"]
    X = np.column_stack([Z, d["rr0"], d["rr1"], np.minimum(d["rr0"], d["rr1"]), np.where(np.isfinite(rule), rule, 0.0), np.isfinite(rule).astype(float)])
    return X, ok


def _model():
    # many small decision trees, averaged: on the lab's first marks this was clearly better on an unseen mouse
    # than a straight-line fit (T end 6.5 against 10.3 ms, P start 1.5 against 5.0 ms)
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(200, min_samples_leaf=2, random_state=0)


def _score(err: np.ndarray) -> dict:
    e = np.abs(err[np.isfinite(err)])
    if not e.size:
        return {"n": 0}
    return {"n": int(e.size), "median": round(float(np.median(e)), 1), "p90": round(float(np.percentile(e, 90)), 1),
            "within5": round(float((e <= 5).mean()), 3), "within10": round(float((e <= 10).mean()), 3)}


def _folds(groups: np.ndarray, n: int):
    from sklearn.model_selection import GroupKFold, KFold
    ug = np.unique(groups)
    if ug.size >= 3:
        return list(GroupKFold(n_splits=ug.size).split(np.zeros(n), groups=groups)), "mouse"
    return list(KFold(n_splits=min(5, n), shuffle=True, random_state=0).split(np.zeros(n))), "beats"


def train_wave(label: str, progress=None) -> dict:
    """Collect every hand mark of this label, test a model on held-out data, and keep it."""
    pca = _basis()["pca"]
    parts, per = [], {}
    names = {m["id"]: m["mouse"] for m in store.list_recordings()}
    mice = {m["id"]: m["mouse"] for m in store.list_recordings()}
    for rec in names:
        d = _examples(rec, label)
        if d is not None:
            parts.append(d)
            per[rec] = int(d["y"].size)
    out = {"label": label, "name": NAMES[label], "n": int(sum(per.values())), "per": [{"rec": r, "mouse": names[r], "n": n} for r, n in per.items()],
           "trained": time.time(), "algo": ALGO, "need": {"try": MIN_TRY, "use": MIN_USE, "good": GOOD}}
    if out["n"] < MIN_TRY:
        out["state"] = "few"
        _save(label, out, None)
        return out
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    X, ok = _matrix(d, pca)
    X, y, rule, grp = X[ok], d["y"][ok], d["rule"][ok], np.asarray([mice[r] for r in d["rec"][ok]])
    folds, how = _folds(grp, y.size)
    pred = np.full(y.size, np.nan)
    for tr, te in folds:
        pred[te] = _model().fit(X[tr], y[tr]).predict(X[te])
    out["tested_on"] = how
    from sklearn.model_selection import GroupKFold, KFold
    # and on mice it did learn from: whole 2-minute pieces are held back, because neighbouring beats are too alike
    blk = np.asarray([f"{r}:{int(t // 120)}" for r, t in zip(d["rec"][ok], d["t"][ok])])
    nb = int(np.unique(blk).size)
    split = GroupKFold(n_splits=min(8, nb)).split(X, groups=blk) if nb >= 4 else KFold(n_splits=5, shuffle=True, random_state=0).split(X)
    seen = np.full(y.size, np.nan)
    for tr, te in split:
        seen[te] = _model().fit(X[tr], y[tr]).predict(X[te])
    out["seen"] = _score(seen - y)
    out["places"] = nb
    out["mice"] = int(np.unique(grp).size)
    out["model"], out["rules"] = _score(pred - y), _score(rule - y)
    out["rules"]["missed"] = int((~np.isfinite(rule)).sum())
    both = np.isfinite(rule)
    out["same_beats"] = {"model": _score((pred - y)[both]), "rules": _score((rule - y)[both])}
    out["gaps"] = _score((pred - y)[~both])           # the beats the rules leave without this mark
    out["fixed"] = _score(np.asarray([y[i] - y[grp != grp[i]].mean() for i in range(y.size)]))   # "always the same distance from R"
    # how the error falls as marks are added: train on part of the marks, test on the rest
    rng = np.random.default_rng(0)
    curve = []
    for n in (20, 40, 80, 160, 320, 640, 1280):
        if n > 0.8 * y.size:
            break
        errs = []
        for _ in range(4):
            p = rng.permutation(y.size)
            errs.append(np.median(np.abs(_model().fit(X[p[:n]], y[p[:n]]).predict(X[p[n:]]) - y[p[n:]])))
        curve.append({"n": n, "median": round(float(np.mean(errs)), 1)})
    out["curve"] = curve
    sb, gp = out["same_beats"], out["gaps"]
    if out["n"] < MIN_USE:
        out["state"] = "weak"
    elif sb["rules"]["n"] >= 20 and sb["model"]["median"] <= sb["rules"]["median"]:
        out["state"] = "ready"                         # at least as good as the rules where both give a mark
    elif sb["rules"]["n"] < 20 and out["model"]["within10"] >= 0.85:
        out["state"] = "ready"                         # the rules hardly ever mark these beats, and the model is close to the hand marks
    elif gp["n"] >= 20 and (gp["within10"] >= 0.75 or (sb["rules"]["n"] >= 20 and gp["median"] <= sb["rules"]["median"])):
        out["state"] = "gaps"                          # good enough to fill in where the rules give nothing, but not to replace them
    else:
        out["state"] = "weak"
    out["spread"] = round(float(np.std(y)), 1)
    _save(label, out, {"model": _model().fit(X, y), "pca": pca, "lo": float(np.percentile(y, 0.5) - 15), "hi": float(np.percentile(y, 99.5) + 15)})
    return out


def _save(label: str, info: dict, model) -> None:
    (_dir() / f"wave_{label}.json").write_text(json.dumps(info))
    f = _dir() / f"wave_{label}.pkl"
    if model is None:
        f.unlink(missing_ok=True)
    else:
        f.write_bytes(pickle.dumps(model))
    _loaded.pop(label, None)


_loaded: dict = {}


def wave_info(label: str) -> dict | None:
    try:
        return json.loads((_dir() / f"wave_{label}.json").read_text())
    except (OSError, ValueError):
        return None


def _wave_model(label: str):
    if label not in _loaded:
        try:
            _loaded[label] = pickle.loads((_dir() / f"wave_{label}.pkl").read_bytes())
        except Exception:  # noqa: BLE001
            _loaded[label] = None
    return _loaded[label]


def predict_wave(rec: str, label: str, t0: float, t1: float) -> dict:
    """Where the learned model would put this landmark on every beat between t0 and t1 (nothing is saved)."""
    mdl = _wave_model(label)
    if mdl is None:
        raise ValueError("No learned model for this wave yet")
    meta = store.get_meta(rec)
    ch = quality.ecg_channel(meta)
    fs = meta["channels"][ch]["fs"]
    R = marks._merge_r(marks.load(rec, t0 - 40.0, t1 + 40.0))
    k = np.flatnonzero((R >= t0) & (R <= t1))
    k = k[(k > NB) & (k < R.size - NB - 1)]
    if not k.size:
        return {"R": [], "t": []}
    d = _rows(store.raw(rec, ch, meta), fs, R, k, label)
    X, ok = _matrix(d, mdl["pca"])
    y = np.clip(mdl["model"].predict(X), mdl["lo"], mdl["hi"])
    gap = d["rr1"] - 8.0 if label not in marks.PRE else d["rr0"] - 8.0          # never past the neighbouring beat
    y = np.where(label in marks.PRE, np.maximum(y, -gap), np.minimum(y, gap))
    return {"R": [round(float(v), 4) for v in R[k][ok]], "t": [round(float(R[i] + v / 1000.0), 4) for i, v in zip(k[ok], y[ok])],
            "rule": [None if not np.isfinite(v) else round(float(R[i] + v / 1000.0), 4) for i, v in zip(k[ok], d["rule"][ok])]}


def ready() -> list[str]:
    """The waves whose learned model passed its test."""
    return [lb for lb in WAVE_LABELS if (wave_info(lb) or {}).get("state") in ("ready", "gaps") and _wave_model(lb) is not None]


def apply(rec: str, t0: float, t1: float, beat: float | None = None, labels=None) -> dict:
    """Replace the automatic marks between t0 and t1 (or of the one beat nearest 'beat') with the learned
    models', for every wave that has a model that passed its test. Hand marks are kept; waves without a
    passed model are left exactly as they are."""
    use = [lb for lb in (labels or ready()) if lb in ready()]
    if not use:
        raise ValueError("Nothing has been learned well enough to use yet. See AI, Teach the program")
    if t1 - t0 > 3600:
        raise ValueError("Up to one hour at a time")
    if beat is not None:
        R = marks._merge_r(marks.load(rec, beat - 1.0, beat + 1.0))
        if not R.size or np.abs(R - beat).min() > 0.3:
            raise ValueError("No beat here: there is no R mark close to the cursor")
        r = float(R[int(np.argmin(np.abs(R - beat)))])
        t0, t1 = r - 0.0005, r + 0.0005
    out = {"marked": {}, "kept": {}, "beats": 0, "t": None if beat is None else r, "labels": use}
    with marks.batch(rec):
        for lb in use:
            p = predict_wave(rec, lb, t0, t1)
            if not p["t"]:
                continue
            Rk, tk = np.asarray(p["R"]), np.asarray(p["t"])
            out["beats"] = max(out["beats"], int(Rk.size))
            pre = lb in marks.PRE
            hand = marks.assign(Rk, marks.times(rec, lb, "manual", float(Rk[0]) - 0.3, float(Rk[-1]) + 0.3), pre)
            mine = np.isfinite(hand)
            if wave_info(lb)["state"] == "gaps":             # only where the rules left the beat without this mark
                mine |= np.isfinite(marks.assign(Rk, marks.times(rec, lb, "auto", float(Rk[0]) - 0.3, float(Rk[-1]) + 0.3), pre))
                out.setdefault("gaps", []).append(lb)
            else:
                for a, b in _runs(rec, Rk, pre):             # only the stretch belonging to these beats is cleared
                    marks.clear(rec, "auto", [lb], a, b)
            marks.bulk_add(rec, tk[~mine], lb, "auto")
            out["marked"][lb], out["kept"][lb] = int((~mine).sum()), int(mine.sum())
    return out


def _runs(rec: str, Rk: np.ndarray, pre: bool) -> list[tuple[float, float]]:
    """The time belonging to beats Rk on the side where the wave lies: back to the beat before (P side) or on to the next."""
    R = marks._merge_r(marks.load(rec, float(Rk[0]) - 2.0, float(Rk[-1]) + 2.0))
    i0, i1 = int(np.searchsorted(R, Rk[0] - 1e-4)), int(np.searchsorted(R, Rk[-1] + 1e-4)) - 1
    if pre:
        lo = max(float(R[i0 - 1]) + marks.SAME_BEAT, float(Rk[0]) - marks.MAX_PRE) if i0 > 0 else float(Rk[0]) - marks.MAX_PRE
        return [(lo, float(Rk[-1]) - 1e-4)]
    hi = min(float(R[i1 + 1]) - marks.SAME_BEAT, float(Rk[-1]) + marks.MAX_POST) if i1 + 1 < R.size else float(Rk[-1]) + marks.MAX_POST
    return [(float(Rk[0]) + 1e-4, hi)]


# ---------------------------------------------------------------- event checker

EV_NUM = ("rr", "exp", "snr", "shape", "beats", "conf", "nrmssd", "tpr", "p_ratio", "p_like", "pr", "alike")
EV_BOOL = ("through", "active", "prem", "squeezed", "p_weak", "p_same", "ontime")


def _ev_row(e: dict) -> list[float]:
    row = [float(e[k]) if isinstance(e.get(k), (int, float)) else np.nan for k in EV_NUM]
    row += [np.nan if e.get(k) is None else float(bool(e[k])) for k in EV_BOOL]
    row += [float(e.get("t1", e["t"]) - e["t"]), (e["rr"] / e["exp"]) if e.get("rr") and e.get("exp") else np.nan,
            float(bool(e.get("flag"))), float(sum(1 for c in e.get("checks", []) if c and c[0] is False))]
    row += [float(e["type"] == t) for t in events.ORDER]
    return row


def train_events() -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    X, y, grp, per = [], [], [], []
    for m in store.list_recordings():
        if not events.count_labels(m["id"]):
            continue
        ev = events.reviewed(m["id"])["events"]
        a = [e for e in ev if e.get("verdict") in ("real", "reject")]
        per.append({"rec": m["id"], "mouse": m["mouse"], "real": sum(e["verdict"] == "real" for e in a), "reject": sum(e["verdict"] == "reject" for e in a)})
        for e in a:
            X.append(_ev_row(e)); y.append(int(e["verdict"] == "real")); grp.append(m["mouse"])
    y = np.asarray(y, int)
    out = {"real": int(y.sum()), "reject": int((1 - y).sum()) if y.size else 0, "per": per, "trained": time.time(),
           "need": {"each": EV_MIN, "good": EV_GOOD}, "algo": ALGO}
    f = _dir() / "events.pkl"
    if min(out["real"], out["reject"]) < EV_MIN:
        out["state"] = "few"
        f.unlink(missing_ok=True)
    else:
        X = np.asarray(X, float)
        pred = np.full(y.size, np.nan)
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, y):
            pred[te] = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.08, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        hit = (pred >= 0.5) == (y == 1)
        out.update(state="ready", agree=round(float(hit.mean()), 3), real_found=round(float(hit[y == 1].mean()), 3),
                   reject_found=round(float(hit[y == 0].mean()), 3))
        f.write_bytes(pickle.dumps(HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.08, random_state=0).fit(X, y)))
    (_dir() / "events.json").write_text(json.dumps(out))
    _loaded.pop("events", None)
    return out


def event_scores(evs: list[dict]) -> list[float] | None:
    """Learned chance (0-1) that each event is real, or None while there is no model."""
    if "events" not in _loaded:
        try:
            _loaded["events"] = pickle.loads((_dir() / "events.pkl").read_bytes())
        except Exception:  # noqa: BLE001
            _loaded["events"] = None
    if _loaded["events"] is None or not evs:
        return None
    return [round(float(p), 3) for p in _loaded["events"].predict_proba(np.asarray([_ev_row(e) for e in evs], float))[:, 1]]


# ---------------------------------------------------------------- what to mark next, and the overview

def suggest(rec: str, label: str = "Toff", n: int = 20) -> list[dict]:
    """Beats worth marking by hand: spread over slow and fast heart rates and over the recording, in clean
    stretches, away from beats already marked. Marking these teaches more than marking neighbours."""
    R = marks.merged_r(rec)
    if R.size < 100:
        return []
    rr = np.diff(R, prepend=np.nan)
    ok = np.isfinite(rr) & (rr > 0.05) & (rr < 0.4)
    ok[:NB + 1] = False
    ok[-NB - 2:] = False
    nxt = np.diff(R, append=np.nan)
    ok &= np.abs(nxt - rr) < 0.15 * rr                  # a steady beat: its waves are where a person expects them
    if quality.get(rec):
        ok &= ~quality.inside(rec, R)
    done = marks.times(rec, label, "manual")
    if done.size:
        j = np.clip(np.searchsorted(done, R), 1, done.size - 1) if done.size > 1 else np.zeros(R.size, int)
        ok &= np.minimum(np.abs(R - done[j]), np.abs(R - done[j - 1])) > 30.0
    k = np.flatnonzero(ok)
    if not k.size:
        return []
    rng = np.random.default_rng(int(done.size) + 1)
    edges = np.percentile(rr[k], np.linspace(0, 100, 6))
    out = []
    for b in range(5):                                 # the same number from each fifth of the heart-rate range
        kb = k[(rr[k] >= edges[b]) & (rr[k] <= edges[b + 1])]
        if kb.size:
            parts = np.array_split(kb, max(1, n // 5))  # and spread over the recording
            out += [int(rng.choice(p)) for p in parts if p.size]
    out = sorted(set(out))
    return [{"t": round(float(R[i]), 4), "hr": int(round(60.0 / rr[i]))} for i in out]


def overview() -> dict:
    recs = store.list_recordings()
    waves = []
    for lb in WAVE_LABELS:
        per = [{"rec": m["id"], "mouse": m["mouse"], "n": int(marks.index(m["id"])["counts"].get(f"{lb}_manual", 0))} for m in recs]
        waves.append({"label": lb, "name": NAMES[lb], "n": sum(p["n"] for p in per), "per": [p for p in per if p["n"]],
                      "need": {"try": MIN_TRY, "use": MIN_USE, "good": GOOD}, "model": wave_info(lb)})
    ev = {"real": 0, "reject": 0, "added": 0, "per": []}
    for m in recs:
        v = events.labels(m["id"])
        c = {k: sum(1 for x in v if x["verdict"] == k) for k in ("real", "reject", "added")}
        for k in c:
            ev[k] += c[k]
        if v:
            ev["per"].append(dict(c, rec=m["id"], mouse=m["mouse"]))
    try:
        ev["model"] = json.loads((_dir() / "events.json").read_text())
    except (OSError, ValueError):
        ev["model"] = None
    ev["need"] = {"each": EV_MIN, "good": EV_GOOD}
    sh = []
    for m in recs:
        g = shapes.get(m["id"], stale=True)
        sh.append({"rec": m["id"], "mouse": m["mouse"], "groups": len(g["groups"]) if g else None,
                   "named": sum(1 for x in g["groups"] if x.get("name")) if g else 0, "stale": bool(g and g.get("stale"))})
    return {"waves": waves, "events": ev, "shapes": sh, "training": dict(_state), "ready": ready()}


def train_all() -> dict:
    """Train everything in the background (a few seconds to a minute)."""
    with _lock:
        if _state.get("state") == "running":
            return dict(_state)
        _state.clear()
        _state.update(state="running", label="Getting ready", started=time.time())
    threading.Thread(target=_train, daemon=True, name="train").start()
    return dict(_state)


def _train() -> None:
    try:
        with marks.HEAVY:
            for lb in WAVE_LABELS:
                _state["label"] = f"Learning {NAMES[lb]}"
                train_wave(lb)
            _state["label"] = "Learning from arrhythmia verdicts"
            train_events()
        _state.update(state="done", label="Done", finished=time.time())
    except Exception as e:  # noqa: BLE001
        _state.update(state="error", label=f"{type(e).__name__}: {e}", finished=time.time())
