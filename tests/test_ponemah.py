"""Import one subject from a real Ponemah folder. Run: python -m tests.test_ponemah "<folder>" [subject]"""
import sys, time
import numpy as np
from server import marks, ponemah, store

folder = sys.argv[1]
sc = ponemah.scan(folder)
for s in sc["subjects"]:
    print(s)
subject = sys.argv[2] if len(sys.argv) > 2 else sc["subjects"][0]["subject"]
t = time.time()
meta = ponemah.import_subject(folder, subject)
print(f"imported {subject} in {time.time() - t:.1f}s  id={meta['id']} duration={meta['duration'] / 3600:.2f} h start={meta['start']}")
for c in meta["channels"]:
    print("  ", c["name"], c["unit"], c["fs"], "Hz", c["n"], "samples", "range", round(c["lo"], 3), round(c["hi"], 3))
print("  source:", {k: v for k, v in meta["source"].items() if k != "folder"})
x = store.raw(meta["id"], 0)
print("  NaN fraction in ECG:", float(np.isnan(x[::97]).mean()))
print("  marks:", {k: v["ponemah"] for k, v in marks.stats(meta["id"]).items()})
s = marks.summary(meta["id"])["metrics"]
print("  from imported marks:", {k: (round(v["median"], 1), v["n"]) for k, v in s.items() if v["n"]})
R = marks.times(meta["id"], "R")
i = np.round(R[1000:6000] * 1000).astype(int)
seg = np.stack([np.asarray(x[j - 10:j + 11]) for j in i])
print("  R mark sits on local max in %.1f%% of 5000 beats" % ((seg.argmax(1) == 10).mean() * 100))
