# diffzoom.py base var page...: big crops where var's hw differs from base: image | label (hw red, print blue) | change (green add, magenta drop)
import sys, os, numpy as np, cv2
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work/scratchpad/eval3/")
base, var = sys.argv[1], sys.argv[2]
for p in sys.argv[3:]:
    d = np.load(L + p + ".npz"); im = d["image"][..., ::-1].copy(); h, w = im.shape[:2]
    rs = lambda t: cv2.resize(cv2.imread(E + t + "/" + p + ".png", -1)[..., 3], (w, h), interpolation=cv2.INTER_NEAREST) > 0
    a, b = rs(base), rs(var); ch = a ^ b
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(ch.astype(np.uint8), np.ones((25, 25), np.uint8)))
    tiles = []
    for k in range(1, n):
        x, y, bw, bh, _ = st[k]; x0, y0 = max(0, x - 20), max(0, y - 15); x1, y1 = min(w, x + bw + 20), min(h, y + bh + 15)
        c = im[y0:y1, x0:x1]; lv = (c * 0.4 + 150).astype(np.uint8); yy = d["y"][y0:y1, x0:x1]
        lv[(yy & 1) > 0] = (220, 120, 0); lv[(yy & 2) > 0] = (0, 0, 230)
        cv = (c * 0.4 + 150).astype(np.uint8); cv[(b & ~a)[y0:y1, x0:x1]] = (0, 180, 0); cv[(a & ~b)[y0:y1, x0:x1]] = (200, 0, 200)
        t = np.vstack([c, lv, cv]); tiles.append(cv2.resize(t, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    W = max(t.shape[1] for t in tiles); out = np.vstack([np.pad(t, ((0, 6), (0, W - t.shape[1]), (0, 0)), constant_values=255) for t in tiles])
    cv2.imwrite("work/dz_%s.png" % p, out); print(p, len(tiles), out.shape)
