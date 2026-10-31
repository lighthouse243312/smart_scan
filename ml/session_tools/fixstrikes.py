# Relabel eye-confirmed strike-throughs in labels_fixed: the pen pixels the labels called print become
# handwriting. Entries in strike_labels.txt: "<id> <page> <k> (x0, y0, x1, y1) <px>" from strikeaudit.py;
# the pen maps are a snapshot of strikeaudit output kept in strike_pen/. Print under the pen (glyph cover) is untouched.
import os, re, shutil, numpy as np, cv2
D = os.path.dirname(os.path.abspath(__file__))
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
BK = L.rstrip("/") + "_prestrike/"
if not os.path.exists(BK): shutil.copytree(L, BK)
by = {}
for line in open(os.path.join(D, "strike_labels.txt")):
    t = line.split(); p = t[1]; box = list(map(int, re.findall(r"\((\d+)\)", line)))
    by.setdefault(p, []).append(box)
for p, boxes in by.items():
    d = dict(np.load(BK + p + ".npz")); y = d["y"].copy(); pen = np.load(os.path.join(D, "strike_pen", p + ".npz"))["pen"] > 0
    pr = (y & 2) == 0; n = 0   # labelled print, or ink left unlabelled at the stroke's rim
    for x0, y0, x1, y1 in boxes:
        # the whole confirmed stroke: crops were cut around its disputed part, its ends run on
        m = np.zeros_like(pen); m[max(0, y0 - 6):y1 + 6, max(0, x0 - 30):x1 + 30] = True; m &= pen & pr
        y[m] = 2; n += m.sum()
        if "valid" in d: d["valid"][m] |= 2
    d["y"] = y; np.savez_compressed(L + p + ".npz", **d); print(p, len(boxes), "boxes", int(n), "px -> hw")
