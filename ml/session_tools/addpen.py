# Union into strike_pen/ the pen a device run added (<tag> alpha minus fv4 alpha, at label size), so the
# confirmed boxes in strike_labels.txt relabel the strike whichever implementation drew it.
import os, sys, numpy as np, cv2
D = os.path.dirname(os.path.abspath(__file__)); tag = sys.argv[1]
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed_prestrike/"; E = D + "/work/scratchpad/eval3/"
for p in sorted({l.split()[1] for l in open(D + "/strike_labels.txt")}):
    h, w = np.load(L + p + ".npz")["image"].shape[:2]; rs = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    add = rs(cv2.imread(E + tag + "/" + p + ".png", -1)[..., 3]) & ~rs(cv2.imread(E + "fv4/" + p + ".png", -1)[..., 3])
    f = D + "/strike_pen/" + p + ".npz"; d = dict(np.load(f)); d["pen"] = ((d["pen"] > 0) | add).astype(np.uint8)
    np.savez_compressed(f, **d); print(p, int(add.sum()))
