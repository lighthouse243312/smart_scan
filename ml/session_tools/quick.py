# Disputed (pen on labelled print, not hw in fv4) pixels per page for the current sx.py
import sys, numpy as np, cv2
sys.path.insert(0, '.'); import sx
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"; E = "work/scratchpad/eval3/fv4/"
for p in sys.argv[1:]:
    d = np.load(L + p + ".npz"); img = cv2.cvtColor(d["image"], cv2.COLOR_RGB2BGR); h, w = img.shape[:2]
    m = cv2.imread(E + p + ".png", -1); rs = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST)
    A = rs(m[..., 3]) > 0; B = rs(m[..., 0]) > 0; G = rs(m[..., 1]) > 0
    pen, _ = sx.explain(img, printMask=((B | G) & ~A).astype(np.uint8))
    yp = ((d["y"] & 1) > 0) & ~((d["y"] & 2) > 0); print(p, "disputed", int(((pen > 0) & yp & ~A).sum()))
