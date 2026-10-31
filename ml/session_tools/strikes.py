# Strike-throughs over print in batch3: labelled handwriting pieces that are long, straight-ish strokes
# running across printed ink. Per version: share of the stroke erased (A), and print around it kept.
import os, sys, numpy as np, cv2
S = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/session_tools/work/"
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = S + "scratchpad/eval3/"; tags = sys.argv[1:]
tot = {t: [0, 0, 0, 0] for t in tags}; crops = []
for f in sorted(os.listdir(E + tags[-1])):
    p = f[:-4]; d = np.load(L + p + ".npz"); img = cv2.cvtColor(d["image"], cv2.COLOR_RGB2BGR); h, w = img.shape[:2]
    v = d["valid"]; yh = ((d["y"] & 2) > 0) & ((v & 2) > 0); yp = ((d["y"] & 1) > 0) & ((v & 1) > 0) & ~yh
    n, l, st, _ = cv2.connectedComponentsWithStats(yp.astype(np.uint8), connectivity=8)
    hs = sorted(st[i][3] for i in range(1, n) if st[i][4] >= 20 and st[i][3] < h / 20); th = hs[len(hs) // 2] if hs else 20
    near_p = cv2.dilate(yp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    n, l, st, _ = cv2.connectedComponentsWithStats(yh.astype(np.uint8), connectivity=8)
    strike = np.zeros((h, w), bool); boxes = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if max(bw, bh) < 2 * th or a < 20: continue
        ys, xs = np.nonzero(l[y:y + bh, x:x + bw] == i); c = np.cov(np.vstack([xs, ys]))
        e = np.linalg.eigvalsh(c)
        if np.sqrt(e[1] / max(e[0], 1e-6)) < 5: continue           # straight-ish line, not a word/loop
        m = l == i
        if (m & near_p).sum() < 0.1 * a: continue                       # crosses print
        strike |= m; boxes.append((x, y, bw, bh))
    if not strike.any(): continue
    ring = (cv2.dilate(strike.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & yp
    line = [p, int(strike.sum())]
    for t in tags:
        A = cv2.resize(cv2.imread(E + t + "/" + f, cv2.IMREAD_UNCHANGED), (w, h), interpolation=cv2.INTER_NEAREST)[..., 3] > 0
        r = (A & strike).sum(); k = (~A & ring).sum()
        tot[t][0] += r; tot[t][1] += strike.sum(); tot[t][2] += k; tot[t][3] += ring.sum()
        line += ["%s %.1f/%.2f" % (t, 100 * r / strike.sum(), 100 * k / max(1, ring.sum()))]
        if t == tags[-1] or t == tags[0]:
            for (x, y, bw, bh) in boxes[:3]:
                x0, y0 = max(0, x - 15), max(0, y - 15); c = img[y0:y + bh + 15, x0:x + bw + 15].copy()
                c[A[y0:y + bh + 15, x0:x + bw + 15]] = (0, 0, 255)
                crops.append((p, bw, t, c))
    print("  ".join(map(str, line)))
for t in tags: print("TOTAL %s: strike erased %.2f%%, print around kept %.2f%%" % (t, 100 * tot[t][0] / tot[t][1], 100 * tot[t][2] / tot[t][3]))
# montage: per strike, original | first tag | last tag
rows = []; byk = {}
for p, bw, t, c in crops: byk.setdefault((p, bw), []).append(c)
for (p, bw), cs in list(byk.items())[:24]:
    x0 = cv2.cvtColor(cv2.imread(S + "x.png") if False else cs[0], cv2.COLOR_BGR2BGR555) if False else None
    sc = 70 / cs[0].shape[0]; t = np.hstack([cv2.resize(c, None, fx=sc, fy=sc) for c in cs])
    cv2.putText(t, p, (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1); rows.append(t[:, :1400])
W = max(r.shape[1] for r in rows)
cv2.imwrite(S + "strike2/montage.jpg", np.vstack([cv2.copyMakeBorder(r, 0, 4, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 85])
