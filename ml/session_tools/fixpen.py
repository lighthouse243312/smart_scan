# Relabel eye-confirmed pen strokes (pen_labels.txt) that labels_fixed called print: within each box, ink the
# given run's mask calls handwriting becomes handwriting. Each page's first edit keeps its original in labels_fixed_prepen/.
import os, shutil, numpy as np, cv2
D = os.path.dirname(os.path.abspath(__file__))
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"; BK = L.rstrip("/") + "_prepen/"
E = D + "/work/scratchpad/eval3/"; os.makedirs(BK, exist_ok=True); by = {}
for line in open(os.path.join(D, "pen_labels.txt")):
    if line.startswith("#") or not line.strip(): continue
    t = line.split(); by.setdefault(t[0], []).append((t[1], list(map(int, t[2:6]))))
for p, boxes in by.items():
    if not os.path.exists(BK + p + ".npz"): shutil.copy(L + p + ".npz", BK + p + ".npz")
    d = dict(np.load(BK + p + ".npz")); y = d["y"].copy(); h, w = y.shape; n = 0
    for tag, (x0, y0, x1, y1) in boxes:
        a = cv2.resize(cv2.imread(E + tag + "/" + p + ".png", -1)[..., 3], (w, h), interpolation=cv2.INTER_NEAREST) > 0
        m = np.zeros((h, w), bool); m[y0:y1, x0:x1] = True; m &= a & (d["ink"] > 0) & ((y & 2) == 0)
        y[m] = 2; d["valid"][m] |= 2; n += m.sum()
    d["y"] = y; np.savez_compressed(L + p + ".npz", **d); print(p, len(boxes), "boxes", int(n), "px -> hw")
