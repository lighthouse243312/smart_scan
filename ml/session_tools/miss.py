# Strike pixels a version leaves (green), larger crops, worst first.
import os, sys, numpy as np, cv2
S = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/session_tools/work/"
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = S + "scratchpad/eval3/"; t = sys.argv[1]; out = []
for f in sorted(os.listdir(E + t)):
    p = f[:-4]; d = np.load(L + p + ".npz"); img = cv2.cvtColor(d["image"], cv2.COLOR_RGB2BGR); h, w = img.shape[:2]
    v = d["valid"]; yh = ((d["y"] & 2) > 0) & ((v & 2) > 0); yp = ((d["y"] & 1) > 0) & ((v & 1) > 0) & ~yh
    n, l, st, _ = cv2.connectedComponentsWithStats(yp.astype(np.uint8), connectivity=8)
    hs = sorted(st[i][3] for i in range(1, n) if st[i][4] >= 20 and st[i][3] < h / 20); th = hs[len(hs) // 2] if hs else 20
    near_p = cv2.dilate(yp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    A = cv2.resize(cv2.imread(E + t + "/" + f, cv2.IMREAD_UNCHANGED), (w, h), interpolation=cv2.INTER_NEAREST)[..., 3] > 0
    n, l, st, _ = cv2.connectedComponentsWithStats(yh.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if max(bw, bh) < 2 * th or a < 20: continue
        ys, xs = np.nonzero(l[y:y + bh, x:x + bw] == i); e = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
        if np.sqrt(e[1] / max(e[0], 1e-6)) < 5: continue
        m = l == i
        if (m & near_p).sum() < 0.1 * a: continue
        miss = m & ~A
        if miss.sum() < 5: continue
        x0, y0 = max(0, x - 20), max(0, y - 20); sl = (slice(y0, y + bh + 20), slice(x0, x + bw + 20))
        c = img[sl].copy(); c2 = c.copy(); c2[miss[sl]] = (0, 200, 0); c2[(A & ~m)[sl]] = (0, 0, 255)
        tt = np.hstack([c, c2]); sc = 110 / tt.shape[0]; tt = cv2.resize(tt, None, fx=sc, fy=sc)
        cv2.putText(tt, "%s %d/%d" % (p, miss.sum(), a), (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
        out.append((miss.sum(), tt))
out.sort(key=lambda z: -z[0]); print([z[0] for z in out])
rows = []; cur = []; ws = 0
for _, tt in out[:20]:
    tt = tt[:, :1300]
    if ws + tt.shape[1] > 1300: rows.append(cur); cur = []; ws = 0
    cur.append(cv2.copyMakeBorder(tt, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))); ws += tt.shape[1] + 6
rows.append(cur); W = max(sum(x.shape[1] for x in r) for r in rows)
cv2.imwrite(S + "strike2/miss_%s.jpg" % t, np.vstack([cv2.copyMakeBorder(np.hstack(r), 0, 4, 0, W - sum(x.shape[1] for x in r), cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 88])
