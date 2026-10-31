# farmont.py <tag> [N]: montage of the largest erased-print components far (>6 px) from any hw label.
# each tile: original (2400 scale crop) | erased-print pixels red over grey ink | label hw red / print blue
import sys, os, numpy as np, cv2
L = "../real/batch3/labels_fixed/"; E = "work/scratchpad/eval3/" + sys.argv[1] + "/"; N = int(sys.argv[2]) if len(sys.argv) > 2 else 48
comps = []
for f in sorted(os.listdir(E)):
    p = f[:-4]; d = np.load(L + p + ".npz"); h, w = d["y"].shape
    m = cv2.resize(cv2.imread(E + f, -1)[..., 3], (w, h), interpolation=cv2.INTER_NEAREST) > 0
    yp, yh = (d["y"] & 1) > 0, (d["y"] & 2) > 0; vp = (d["valid"] & 1) > 0
    pe = m & yp & ~yh & vp; dist = cv2.distanceTransform((~yh).astype(np.uint8), cv2.DIST_L2, 3)
    far = cv2.dilate((pe & (dist > 6)).astype(np.uint8), np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(far, connectivity=8)
    for i in range(1, n):
        x, y, bw, bh, _ = st[i]; c = int((pe & (lab == i)).sum())
        if c >= 30: comps.append((c, p, x, y, bw, bh))
comps.sort(reverse=True); tiles = []
with open("work/far_index.txt", "w") as fo:
    for k, (c, p, x, y, bw, bh) in enumerate(comps[:N]):
        d = np.load(L + p + ".npz"); img = d["image"][..., ::-1]; h, w = d["y"].shape
        m = cv2.resize(cv2.imread(E + p + ".png", -1)[..., 3], (w, h), interpolation=cv2.INTER_NEAREST) > 0
        yp, yh = (d["y"] & 1) > 0, (d["y"] & 2) > 0; vp = (d["valid"] & 1) > 0
        cx, cy = x + bw // 2, y + bh // 2; x0, y0 = max(0, cx - 110), max(0, cy - 30); x1, y1 = min(w, x0 + 220), min(h, y0 + 60)
        a = img[y0:y1, x0:x1].copy()
        b = np.full_like(a, 255); b[(d["ink"] > 0)[y0:y1, x0:x1]] = (190, 190, 190); b[m[y0:y1, x0:x1]] = (90, 90, 90); b[(m & yp & ~yh & vp)[y0:y1, x0:x1]] = (0, 0, 255)
        l = np.full_like(a, 255); l[yp[y0:y1, x0:x1]] = (255, 0, 0); l[yh[y0:y1, x0:x1]] = (0, 0, 255)
        t = np.hstack([a, b, l]); t = cv2.copyMakeBorder(t, 0, 220 - 0 - t.shape[0] if t.shape[0] < 60 else 0, 0, 660 - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) if t.shape != (60, 660, 3) else t
        t = cv2.resize(t[:60, :660], None, fx=1.5, fy=1.5); cv2.putText(t, "%d %s %d" % (k, p, c), (3, 14), 0, 0.45, (0, 140, 0), 1)
        tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0)))
        fo.write("%d %s %d %d %d %d %d\n" % (k, p, c, x, y, bw, bh))
for i in range(0, len(tiles), 12): cv2.imwrite("work/far_%d.png" % (i // 12), np.vstack(tiles[i:i + 12]))
print(len(comps), sum(c[0] for c in comps))
