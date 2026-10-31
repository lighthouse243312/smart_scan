# Relabel eye-confirmed print letters (print_labels.txt) that labels_fixed called handwriting: within each
# box, ink labelled hw becomes print. Each page's first edit keeps its original in labels_fixed_preprint/.
import os, shutil, numpy as np
D = os.path.dirname(os.path.abspath(__file__))
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"; BK = L.rstrip("/") + "_preprint/"
os.makedirs(BK, exist_ok=True); by = {}
for line in open(os.path.join(D, "print_labels.txt")):
    if line.startswith("#") or not line.strip(): continue
    t = line.split(); by.setdefault(t[0], []).append(list(map(int, t[1:5])))
for p, boxes in by.items():
    if not os.path.exists(BK + p + ".npz"): shutil.copy(L + p + ".npz", BK + p + ".npz")
    d = dict(np.load(BK + p + ".npz")); y = d["y"].copy(); n = 0
    for x0, y0, x1, y1 in boxes:
        m = np.zeros(y.shape, bool); m[y0:y1, x0:x1] = True; m &= (y & 2) > 0
        y[m] = 1; d["valid"][m] |= 1; n += m.sum()
    d["y"] = y; np.savez_compressed(L + p + ".npz", **d); print(p, len(boxes), "boxes", int(n), "px -> print")
