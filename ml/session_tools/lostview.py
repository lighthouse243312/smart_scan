# lostview.py base var pages...: crops where var drops hw-labelled pixels that base had (image | changes | labels)
import sys, numpy as np, cv2
L = "../real/batch3/labels_fixed/"; E = "work/scratchpad/eval3/"; base, var = sys.argv[1], sys.argv[2]; rows = []
for p in sys.argv[3:]:
    d = np.load(L + p + ".npz"); h, w = d["y"].shape; img = d["image"][..., ::-1]
    rs = lambda t: cv2.resize(cv2.imread(E + t + "/" + p + ".png", -1)[..., 3], (w, h), interpolation=cv2.INTER_NEAREST) > 0
    a, b = rs(base), rs(var); yh = (d["y"] & 2) > 0; lost = a & ~b & yh
    n, l, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((a & ~b).astype(np.uint8), np.ones((15, 15), np.uint8)))
    for i in range(1, n):
        x, y, bw, bh, _ = st[i]; c = int((lost & (l == i)).sum())
        if c == 0: continue
        x0, y0 = max(0, x - 60), max(0, y - 20); x1, y1 = min(w, x + bw + 60), min(h, y + bh + 20)
        t = img[y0:y1, x0:x1].copy(); t2 = t.copy(); t2[(a & ~b)[y0:y1, x0:x1]] = (0, 200, 0); t2[lost[y0:y1, x0:x1]] = (0, 0, 255)
        lb = np.full_like(t, 255); lb[((d["y"] & 1) > 0)[y0:y1, x0:x1]] = (255, 0, 0); lb[yh[y0:y1, x0:x1]] = (0, 0, 255)
        tt = cv2.resize(np.hstack([t, t2, lb]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST); print(p, c, x, y, bw, bh)
        rows.append(cv2.copyMakeBorder(tt, 2, 2, 2, max(0, 1200 - tt.shape[1]), cv2.BORDER_CONSTANT, value=0)[:, :1200])
cv2.imwrite("work/lost.png", np.vstack(rows))
