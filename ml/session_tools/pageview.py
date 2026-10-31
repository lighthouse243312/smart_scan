# Crops where <var> erases pure print that <base> keeps, for the given pages -> work/pv_<page>.jpg
import sys, os, numpy as np, cv2
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work/scratchpad/eval3/")
base, var = sys.argv[1], sys.argv[2]
for p in sys.argv[3:]:
    d = np.load(L + p + ".npz"); img = cv2.cvtColor(d["image"], cv2.COLOR_RGB2BGR); h, w = img.shape[:2]
    rs = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    a = rs(cv2.imread(E + base + "/" + p + ".png", -1)[..., 3]); b = rs(cv2.imread(E + var + "/" + p + ".png", -1)[..., 3])
    bad = b & ~a & ((d["y"] & 1) > 0) & ((d["y"] & 2) == 0)
    n, l, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(bad.astype(np.uint8), np.ones((15, 15), np.uint8)))
    tiles = []
    for k in sorted(range(1, n), key=lambda k: -bad[l == k].sum())[:12]:
        x, y, bw, bh, _ = st[k]; X0, Y0 = max(0, x - 20), max(0, y - 15); X1, Y1 = min(w, x + bw + 20), min(h, y + bh + 15)
        c = img[Y0:Y1, X0:X1].copy(); o = c.copy(); o[bad[Y0:Y1, X0:X1]] = (0, 0, 255)
        t = np.hstack([c, o]); s = min(70 / t.shape[0], 680 / t.shape[1]); t = cv2.resize(t, None, fx=s, fy=s)
        tiles.append(cv2.copyMakeBorder(t, 0, 74 - t.shape[0], 0, 690 - t.shape[1], cv2.BORDER_CONSTANT, value=(220, 220, 220)))
    if tiles:
        if len(tiles) % 2: tiles.append(np.full_like(tiles[0], 220))
        cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)), "work/pv_%s.jpg" % p), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
