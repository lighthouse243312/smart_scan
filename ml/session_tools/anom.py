# Font anomaly statistics on a page: for straight segments found by oriented line openings, how does
# the page's own print look along them, versus a pen line? Prints per-segment features.
import sys, numpy as np, cv2
img = cv2.imread(sys.argv[1]); g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
ink = ((bg.astype(int) - g) > 40).astype(np.uint8)
n, l, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
hs = sorted(st[k][3] for k in range(1, n) if st[k][4] >= 15 and st[k][3] < g.shape[0] / 20); th = hs[len(hs) // 2]
L = int(round(1.6 * th)); print("textH", th, "line len", L)
seg = np.zeros_like(ink)
for a in np.arange(-12, 12.1, 2):
    k = np.zeros((L + 2, L + 2), np.uint8); c = (L + 1) / 2; t = np.tan(np.radians(a))
    for x in range(L): k[int(round(c + (x - c) * t)), x] = 1
    seg |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)
cv2.imwrite(sys.argv[2], cv2.resize(np.where(seg[..., None] > 0, (0, 0, 255), img).astype(np.uint8), None, fx=1, fy=1))
n, l, st, _ = cv2.connectedComponentsWithStats(seg, connectivity=8)
for k in range(1, n):
    x, y, w, h, a = st[k]
    print("seg x%4d y%4d w%3d h%2d len/th %.1f thick %.1f" % (x, y, w, h, w / th, a / max(w, 1)))
