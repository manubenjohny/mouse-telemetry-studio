"""Re-mark a range and print interval statistics. Run: python -m tests.test_remark <rec-id|synth> [t0 t1] [detect]"""
import sys, time
import numpy as np
from server import delineate, marks, store, synth

arg = sys.argv[1]
made = None
if arg == "synth":
    meta, _ = synth.generate(duration=300, name="remark-test"); made = arg = meta["id"]
    from server import detect; detect.detect_r(arg, 0)
t0 = float(sys.argv[2]) if len(sys.argv) > 3 else None
t1 = float(sys.argv[3]) if len(sys.argv) > 3 else None
anchor = "detect" if "detect" in sys.argv else "existing"
try:
    t = time.time()
    rep = delineate.remark(arg, 0, t0, t1, anchor=anchor)
    n = rep["beats"]
    print(f"remark {anchor}: {n} beats in {time.time() - t:.1f}s")
    print("  marked %:", {k: round(100 * v / n, 1) for k, v in rep["marked"].items()})
    for name, src in [("ours", None), ("ponemah", ("ponemah",))]:
        R, a = marks.per_beat(arg, src)
        sel = (R >= (t0 or 0)) & (R <= (t1 or 1e12))
        if not sel.any(): continue
        off = {lb: np.nanmedian((v[sel] - R[sel]) * 1000) if np.isfinite(v[sel]).any() else None for lb, v in a.items()}
        print(f"  {name}: median offset from R (ms):", {k: (None if v is None else round(float(v), 1)) for k, v in off.items()})
        m = marks.measurements(arg, src)
        print("     ", {k: (round(float(np.nanmedian(v[sel])), 1), int(np.isfinite(v[sel]).sum())) for k, v in m.items() if k != "t_R_s" and np.isfinite(v[sel]).any()})
finally:
    if made: marks.clear(made); store.delete_recording(made)
