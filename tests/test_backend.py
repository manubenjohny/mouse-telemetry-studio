"""Backend checks on synthetic data. Run:  python -m tests.test_backend [minutes]"""
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from server import detect, importers, marks, store, synth


def main(minutes: float = 10.0):
    t = time.time()
    meta, truth = synth.generate(duration=minutes * 60, name="test")
    rec = meta["id"]
    print(f"generate+pyramid {minutes:g} min: {time.time() - t:.2f}s, levels={meta['channels'][0]['levels']}")
    try:
        raw = store.raw(rec, 0)
        # pyramid windows must bound the raw data exactly
        for t0, t1 in [(0, meta["duration"]), (12.3, 80.7), (5.0, 5.9), (100.0, 100.05)]:
            t = time.time()
            kind, s, dt, arr = store.window(rec, 0, t0, t1, 1200)
            ms = (time.time() - t) * 1000
            a, b = int(t0 * 1000), int(np.ceil(t1 * 1000)) + 1
            if kind == "minmax":
                assert arr[0::2].min() <= raw[a:b].min() + 1e-6 and arr[1::2].max() >= raw[a:b].max() - 1e-6
                assert abs(arr[0::2].min() - raw[a:b].min()) < 0.5 and len(arr) // 2 <= 2 * 1200 + 2
            else:
                assert np.array_equal(arr, raw[a:b])
            print(f"  window {t1 - t0:9.2f}s -> {kind:6s} {len(arr):5d} values in {ms:.1f} ms")

        t = time.time()
        res = detect.detect_r(rec, 0)
        det = marks.times(rec, "R")
        print(f"R detection: {res['added']} peaks in {time.time() - t:.2f}s (truth {truth.size})")
        i = np.clip(np.searchsorted(truth, det), 1, truth.size - 1)
        err = np.minimum(np.abs(det - truth[i]), np.abs(det - truth[i - 1]))
        tp = int((err <= 0.003).sum())
        i = np.clip(np.searchsorted(det, truth), 1, det.size - 1)
        found = np.minimum(np.abs(truth - det[i]), np.abs(truth - det[i - 1])) <= 0.003
        print(f"  sensitivity {found.mean() * 100:.2f}%  precision {tp / det.size * 100:.2f}%")
        assert found.mean() > 0.97 and tp / det.size > 0.97

        # hand-annotate 3 beats, propagate, check intervals
        for r in det[100:103]:
            for lb, off in [("Pon", -0.046), ("P", -0.038), ("Q", -0.006), ("S", 0.004), ("J", 0.007),
                            ("T", 0.012), ("Toff", 0.045)]:
                marks.add(rec, r + off, lb)
        rep = detect.propagate(rec)
        s = marks.summary(rec)["metrics"]
        print("  propagate:", {k: v["added"] for k, v in rep.items()})
        print("  PR %.1f  QRS %.1f  QT %.1f  HR %.0f" % (s["PR_ms"]["mean"], s["QRS_ms"]["mean"],
                                                         s["QT_ms"]["mean"], s["HR_bpm"]["median"]))
        assert abs(s["PR_ms"]["mean"] - 40) < 0.5 and abs(s["QRS_ms"]["mean"] - 13) < 0.5
        assert abs(s["QT_ms"]["mean"] - 51) < 0.5 and 500 < s["HR_bpm"]["median"] < 650
        assert marks.csv(rec).count("\n") == det.size + 1
        assert marks.query(rec, 0, 1e9)["marks"] is None and len(marks.query(rec, 10, 11)["marks"]) > 50

        # importers: CSV with time column and header, and a hand-built EDF
        with tempfile.TemporaryDirectory() as d:
            x = np.asarray(raw[:5000], dtype=np.float64)
            p = Path(d) / "a.csv"
            np.savetxt(p, np.c_[np.arange(5000) / 2000.0, x], delimiter=",", header="time,ECG", comments="")
            m = importers.import_file(p, "a.csv")
            assert m["channels"][0]["name"] == "ECG" and abs(m["channels"][0]["fs"] - 2000) < 1e-6
            assert np.allclose(store.raw(m["id"], 0), x, atol=1e-5)
            store.delete_recording(m["id"])

            p = Path(d) / "a.edf"
            dig = np.round(x / 2.0 * 32767).astype("<i2")
            def f(v, w): return str(v).ljust(w).encode("ascii")[:w]
            hdr = (f("0", 8) + f("", 80) + f("", 80) + f("01.01.26", 8) + f("00.00.00", 8) + f(512, 8) + f("", 44)
                   + f(5, 8) + f(1, 8) + f(1, 4)
                   + f("ECG", 16) + f("", 80) + f("mV", 8) + f(-2, 8) + f(2, 8) + f(-32768, 8) + f(32767, 8)
                   + f("", 80) + f(1000, 8) + f("", 32))
            assert len(hdr) == 512
            p.write_bytes(hdr + dig.tobytes())
            m = importers.import_file(p, "a.edf")
            assert m["channels"][0]["fs"] == 1000 and m["channels"][0]["unit"] == "mV"
            assert np.allclose(store.raw(m["id"], 0), x, atol=1e-3)
            store.delete_recording(m["id"])
        print("importers ok")
        print("ALL OK")
    finally:
        marks.clear(rec)
        store.delete_recording(rec)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 10.0)
