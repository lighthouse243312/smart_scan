# Per-page counts behind the totals: for variant vs base, the pages that lose hw recall (hw px dropped),
# add hw false positives on ink, and erase pure print. Sorted worst first.
import sys, os, numpy as np, cv2
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work/scratchpad/eval3/")
base, var = sys.argv[1], sys.argv[2]; KEY = sys.argv[3] if len(sys.argv) > 3 else "hw"; rows = []
for f in sorted(os.listdir(E + base)):
    p = f[:-4]; d = np.load(L + p + ".npz"); h, w = d["image"].shape[:2]
    rs = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    a = rs(cv2.imread(E + base + "/" + f, -1)[..., 3]); b = rs(cv2.imread(E + var + "/" + f, -1)[..., 3])
    yp, yh = (d["y"] & 1) > 0, (d["y"] & 2) > 0; vp, vh = (d["valid"] & 1) > 0, (d["valid"] & 2) > 0
    vh = vh & ~(yh & ~(cv2.erode(yh.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)); ink = d["ink"] > 0
    tp = lambda m: int((m & yh & vh).sum()); fp = lambda m: int((m & ~yh & vh & ink).sum()); po = lambda m: int((m & yp & ~yh & vp).sum())
    rows.append((p, tp(b) - tp(a), fp(b) - fp(a), po(b) - po(a)))
print("page   d_hwTP  d_hwFP  d_printErased")
top = [r for r in rows if any(r[1:])] if KEY == "all" else sorted(rows, key=lambda r: (-r[3] if KEY == "print" else r[1], -r[2]))[:15]
for r in top: print("%-6s %7d %7d %7d" % r)
print("sum    %7d %7d %7d" % tuple(sum(r[i] for r in rows) for i in (1, 2, 3)))
