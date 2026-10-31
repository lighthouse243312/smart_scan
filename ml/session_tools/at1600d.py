# Run sx.py the way the app does: on the page at the working size (long side 1600, INTER_AREA), with the
# print mask of a device mask at that size. Usage: at1600.py <tag> <page> [DBG]
import sys, numpy as np, cv2
sys.path.insert(0, "."); import sx_dbg as sx
tag, p = sys.argv[1], sys.argv[2]
full = cv2.imread("/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/" + p + ".png"); H, W = full.shape[:2]
s = 1600 / max(H, W); w, h = round(W * s), round(H * s)
img = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
m = cv2.imread("work/scratchpad/eval3/" + tag + "/" + p + ".png", -1); rs = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST) > 0
A, B, G = rs(m[..., 3]), rs(m[..., 0]), rs(m[..., 1])
pen, cov = sx.explain(img, printMask=((B | G) & ~A).astype(np.uint8), DBG=len(sys.argv) > 3)
print("pen", int(pen.sum()), "new", int(((pen > 0) & ~A).sum()))
np.save("work/pen1600_%s.npy" % p, pen)
