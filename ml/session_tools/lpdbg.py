# lpdbg.py <tag> <page> x0 y0 x1 y1 (label coords): LoopPeel's gates (LoopPeel.kt) on the ink pieces in a box, at 1600 px
import sys, numpy as np, cv2
sys.path.insert(0, "."); from fontvote import Font
p = sys.argv[2]; box = list(map(int, sys.argv[3:7]))
img = cv2.imread("../real/batch3/" + p + ".png"); mask = cv2.imread("work/scratchpad/eval3/" + sys.argv[1] + "/" + p + ".png", -1)
k_ = 1600 / max(img.shape[:2]); sz = (round(img.shape[1] * k_), round(img.shape[0] * k_))
img = cv2.resize(img, sz, interpolation=cv2.INTER_AREA); mask = cv2.resize(mask, sz, interpolation=cv2.INTER_NEAREST)
H, W = img.shape[:2]; hw = mask[..., 3] > 0; pr = mask[..., 0] > 127; pure = pr & ~hw
g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)); ink = cv2.subtract(bg, g) > 40
lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float64); ch = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
cp = np.median(ch[pure & ink]); ink &= ~(ch > cp + 16)
n, l, st, _ = cv2.connectedComponentsWithStats(pure.astype(np.uint8), connectivity=8)
hs = sorted(st[i, 3] for i in range(1, n) if st[i, 4] >= 20 and st[i, 3] < H // 20); th = float(hs[len(hs) // 2])
dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3); dm = cv2.dilate(dt, np.ones((3, 3), np.uint8))
r = np.sort(dt[(dt > 0) & (dt >= dm)]); K = max(2.0, 2 * r[len(r) // 2])
print("th", th, "k", K, "cPrint", cp)
n, l, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
s = H / 1536; x0, y0, x1, y1 = [int(v * s) for v in box]
gap = int(0.25 * th) | 1; ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
for c in np.unique(l[y0:y1, x0:x1]):
    if c == 0: continue
    x, y, bw, bh, a = st[c]
    if a < 50: continue
    msg = "piece %d at %d,%d %dx%d" % (c, x, y, bw, bh)
    if bh < 0.9 * th or bh > 3.5 * th or bw < 0.9 * th or bw > 12 * th: print(msg, "SIZE"); continue
    pad = gap + 2; rx, ry = max(0, x - pad), max(0, y - pad); rx1, ry1 = min(W, x + bw + pad), min(H, y + bh + pad)
    C = (l[ry:ry1, rx:rx1] == c).astype(np.uint8) * 255; Cc = cv2.morphologyEx(C, cv2.MORPH_CLOSE, ck)
    ff = Cc.copy(); fm = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8); cv2.floodFill(ff, fm, (0, 0), 128)
    filled = ff != 128; hole = filled & (Cc == 0); ys = np.nonzero(filled)[0]
    fh = ys.max() - ys.min() + 1
    if fh < 1.3 * th or hole.sum() < 0.25 * th * th or hole.sum() < 0.05 * filled.sum():
        print(msg, "HOLE fillH %d hole %d fill %d (need fillH>=%.0f hole>=%.0f)" % (fh, hole.sum(), filled.sum(), 1.3 * th, 0.25 * th * th)); continue
    dOut = cv2.distanceTransform(filled.astype(np.uint8), cv2.DIST_L2, 3); dHole = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 3)
    inC = C > 0; dC = cv2.dilate(cv2.distanceTransform(C, cv2.DIST_L2, 3), np.ones((3, 3), np.uint8))
    v = np.sort(2 * dC[inC & (dOut <= 1.5)]); wr = min(max(v[(len(v) * 3) // 4], 1.5), 1.8 * K) if len(v) else K
    rim0 = inC & (dOut <= wr + 0.5); inner = inC & (dOut > wr + 1.5); rim = rim0 & (dHole <= wr + 2.5)
    if inner.sum() < 0.5 * th * K: print(msg, "INNER %d < %.0f (wr %.1f)" % (inner.sum(), 0.5 * th * K, wr)); continue
    bnd = filled & (dOut <= 1.5); near = cv2.dilate(rim0.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    cov = (bnd & inC & near).sum()
    if cov < 0.6 * max(1, bnd.sum()): print(msg, "COVER %d/%d" % (cov, bnd.sum())); continue
    rm = rim.astype(np.uint8); L = int(1.5 * th)
    stra = (cv2.morphologyEx(rm, cv2.MORPH_OPEN, np.ones((1, L), np.uint8)) | cv2.morphologyEx(rm, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8))).sum()
    if stra > 0.3 * rim.sum(): print(msg, "STRAIGHT %d/%d" % (stra, rim.sum())); continue
    sub = inner & ~rim; P = pure[ry:ry1, rx:rx1]; HWm = hw[ry:ry1, rx:rx1]
    prI = (sub & P).sum(); hwI = (sub & ~P & HWm).sum(); yy = np.nonzero(sub)[0]
    if prI < 30 or prI * 2 < hwI or yy.max() - yy.min() + 1 < 0.6 * th: print(msg, "ENCLOSED print %d hw %d height %d" % (prI, hwI, yy.max() - yy.min() + 1)); continue
    rh_ = (rim & HWm).sum()
    if rh_ < 0.4 * rim.sum(): print(msg, "RIMHW %d/%d" % (rh_, rim.sum())); continue
    print(msg, "PEELED wr %.1f rim %d inner %d" % (wr, rim.sum(), inner.sum()))
    cv2.imwrite("work/lp_%d.png" % c, cv2.resize(np.dstack([rim * 255, (inner & ~rim) * 255, C]).astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
