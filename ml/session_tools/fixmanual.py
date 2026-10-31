# Manual label fix (viewed one by one in font/wrongFV3.jpg): printed pixels labelled handwriting next to
# colour pen marks -- dashed rule c06_3, "/" c08_1, "D." rim c10_3, "d" c10_3, "(" c14_2.
import os, numpy as np, cv2
S = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/session_tools/work/"
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = S + "scratchpad/eval3/"
for f in sorted(os.listdir(E + "b0")):
    p = f[:-4]; d = dict(np.load(L + p + ".npz")); h, w = d["image"].shape[:2]
    yh = ((d["y"] & 2) > 0) & ((d["valid"] & 2) > 0)
    a = cv2.resize(cv2.imread(E + "b0/" + f, cv2.IMREAD_UNCHANGED), (w, h), interpolation=cv2.INTER_NEAREST)[..., 3] > 0
    b = cv2.resize(cv2.imread(E + "fv3/" + f, cv2.IMREAD_UNCHANGED), (w, h), interpolation=cv2.INTER_NEAREST)[..., 3] > 0
    n, l, st, _ = cv2.connectedComponentsWithStats((a & ~b & yh).astype(np.uint8), connectivity=8)
    fix = np.isin(l, [i for i in range(1, n) if st[i][4] >= 8])
    if fix.sum() == 0: continue
    d["y"] = np.where(fix, (d["y"] & np.uint8(253)) | np.uint8(1), d["y"]).astype(d["y"].dtype)
    np.savez_compressed(L + p + ".npz", **d); print(p, int(fix.sum()))
