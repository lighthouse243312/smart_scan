# Absolute per-page errors for one eval3 tag: missed hw, hw false positives on ink, pure print erased.
import sys, os, numpy as np, cv2
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work/scratchpad/eval3/")
t = sys.argv[1]; KEY = sys.argv[2] if len(sys.argv) > 2 else "fn"; rows = []
for f in sorted(os.listdir(E + t)):
    p = f[:-4]; d = np.load(L + p + ".npz"); h, w = d["image"].shape[:2]
    m = cv2.resize(cv2.imread(E + t + "/" + f, -1)[..., 3], (w, h), interpolation=cv2.INTER_NEAREST) > 0
    yp, yh = (d["y"] & 1) > 0, (d["y"] & 2) > 0; vp, vh = (d["valid"] & 1) > 0, (d["valid"] & 2) > 0
    vh = vh & ~(yh & ~(cv2.erode(yh.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)); ink = d["ink"] > 0
    rows.append((p, int((yh & vh).sum()), int((~m & yh & vh).sum()), int((m & ~yh & vh & ink).sum()), int((m & yp & ~yh & vp).sum())))
k = {"fn": 2, "fp": 3, "print": 4}[KEY]
print("page     hw     fn     fp  printErased")
for r in sorted(rows, key=lambda r: -r[k])[:20]: print("%-6s %6d %6d %6d %6d" % r)
print("sum    %6d %6d %6d %6d" % tuple(sum(r[i] for r in rows) for i in (1, 2, 3, 4)))
