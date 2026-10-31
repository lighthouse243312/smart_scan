# Font explanation of struck words: clean printed glyphs of the page (shapes that repeat) are matched
# into the regions a straight line crosses; ink the glyphs explain is print, the rest along the line pen.
import sys, os, numpy as np, cv2
BAND = int(os.environ.get('BAND', 5)); HIT = float(os.environ.get('HIT', 0.97))
img = cv2.imread(sys.argv[1]); g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); H, W = g.shape
bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
ink = ((bg.astype(int) - g) > 60).astype(np.uint8)
n, l, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
hs = sorted(st[k][3] for k in range(1, n) if st[k][4] >= 15 and st[k][3] < H / 20); th = hs[len(hs) // 2]
# straight lines
L = int(round(1.6 * th)); seg = np.zeros_like(ink)
for a in np.arange(-12, 12.1, 2):
    k = np.zeros((L + 2, L + 2), np.uint8); c = (L + 1) / 2; t = np.tan(np.radians(a))
    for x in range(L): k[int(round(c + (x - c) * t)), x] = 1
    seg |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)
segD = cv2.dilate(seg, np.ones((3, 3), np.uint8))
# glyph bank: clean components (not touching a line) of letter size; keep shapes that repeat
def shp(m):
    v = cv2.resize(m.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).ravel(); return v / (np.linalg.norm(v) + 1e-6)
cand = []
for k in range(1, n):
    x, y, w, h, a = st[k]
    if a < 12 or h < 0.4 * th or h > 1.7 * th or w > 2.2 * th: continue
    m = (l[y:y + h, x:x + w] == k)
    if (segD[y:y + h, x:x + w] & m).any(): continue
    cand.append((w, h, shp(m), m))
bank = []
for i, (w, h, v, m) in enumerate(cand):
    tw = sum(1 for j, (w2, h2, v2, _) in enumerate(cand) if j != i and abs(w2 - w) <= 1 and abs(h2 - h) <= 1 and v @ v2 > 0.93)
    if tw >= 2 and not any(abs(b.shape[1] - w) <= 1 and abs(b.shape[0] - h) <= 1 and shp(b) @ v > 0.97 for b in bank): bank.append(m)
# the body font's stroke weight: area over skeleton length; bold headings and pen pieces differ
def weight(m):
    sk = cv2.ximgproc.thinning(m.astype(np.uint8) * 255) if hasattr(cv2, "ximgproc") else None
    if sk is None:
        d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 3); return 2 * d.max()
    return m.sum() / max(1, (sk > 0).sum())
ws = np.array([weight(b) for b in bank]); wm = np.median(ws)
bank = [b for b, x in zip(bank, ws) if abs(x - wm) <= 0.25 * wm]
print("textH", th, "stroke weight %.2f" % wm, "glyph classes", len(bank))
# regions: line components of a struck length, in a text line (not a rule)
nS, lS, sS, _ = cv2.connectedComponentsWithStats(seg, connectivity=8)
pen = np.zeros_like(ink); prt = np.zeros_like(ink); regs = []
for s in range(1, nS):
    x, y, w, h, a = sS[s]
    if w > 12 * th: continue
    x0, x1 = max(0, x - th), min(W, x + w + th); y0, y1 = max(0, y - int(1.2 * th)), min(H, y + h + int(1.2 * th))
    I = ink[y0:y1, x0:x1].astype(np.float32); line = segD[y0:y1, x0:x1] > 0
    band = cv2.dilate(seg[y0:y1, x0:x1], np.ones((BAND, BAND), np.uint8)) > 0
    clean = (~band).astype(np.float32)
    HB = int(os.environ.get('HB', BAND)); bandH = cv2.dilate(seg[y0:y1, x0:x1], np.ones((HB, HB), np.uint8)) > 0
    SB = int(os.environ.get('SB', 3)); Is = I * (cv2.dilate(seg[y0:y1, x0:x1], np.ones((SB, SB), np.uint8)) == 0)
    cleanH = (~bandH).astype(np.float32); Id = cv2.dilate(I, np.ones((3, 3), np.uint8)) * cleanH; Ie = I * cleanH
    # vertical ink run through each pixel; the pen's own thickness is its median along the line
    Ib = I > 0; up = np.zeros(I.shape, int); dn = np.zeros(I.shape, int)
    for r in range(I.shape[0]): up[r] = np.where(Ib[r], (up[r - 1] if r else 0) + 1, 0)
    for r in range(I.shape[0] - 1, -1, -1): dn[r] = np.where(Ib[r], (dn[r + 1] if r < I.shape[0] - 1 else 0) + 1, 0)
    rv = up + dn - 1; onl = seg[y0:y1, x0:x1] > 0
    tpen = np.median(rv[onl]) if onl.any() else 3
    # a band pixel is evidence for a glyph only where the ink is thicker than the pen alone
    sup = (Ib & band & (~onl | (rv > tpen + 1))).astype(np.float32)
    Ev = Id + sup
    cover = np.zeros(I.shape, np.uint8); found = []
    for T in bank:
        th_, tw_ = T.shape
        if th_ > I.shape[0] or tw_ > I.shape[1]: continue
        Tf = T.astype(np.float32); nT = Tf.sum()
        hull = np.zeros(T.shape, np.uint8); cs, _ = cv2.findContours(T.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cs))], 1)
        R = (hull > 0) & (cv2.dilate(T.astype(np.uint8), np.ones((int(os.environ.get('RD', 3)),) * 2, np.uint8)) == 0)
        # glyph ink present (1 px slack), judged off the pen's band only
        den = cv2.matchTemplate(cleanH, Tf, cv2.TM_CCORR)
        exact = cv2.matchTemplate(Ie, Tf, cv2.TM_CCORR) / np.maximum(den, 1)
        hit = np.where((den >= 0.5 * nT) & (exact >= float(os.environ.get('EXACT', 0.8))), cv2.matchTemplate(Id, Tf, cv2.TM_CCORR) / np.maximum(den, 1), 0)
        # tie-break: of the glyph's pixels on the band, the share the ink there backs (thicker than the pen)
        bandT = np.maximum(nT - den, 1)
        back = np.where(nT - den >= 1, cv2.matchTemplate(sup, Tf, cv2.TM_CCORR) / bandT, 1)
        # extra ink inside the glyph box, not on the line, not the glyph's
        extra = cv2.matchTemplate(I * clean, R.astype(np.float32), cv2.TM_CCORR) / max(1, R.sum())
        offn = cv2.matchTemplate(Is, Tf, cv2.TM_CCORR)
        onpen = cv2.matchTemplate(onl.astype(np.float32), Tf, cv2.TM_CCORR)
        ys, xs = np.nonzero((hit >= HIT) & (extra <= float(os.environ.get('EX', 0.08))))
        for yy, xx in zip(ys, xs): found.append((hit[yy, xx] - 3 * extra[yy, xx] + float(os.environ.get("BK", 0.01)) * back[yy, xx], nT, xx, yy, T, onpen[yy, xx], exact[yy, xx], offn[yy, xx]))
    found.sort(key=lambda z: (-round(z[0], 2), -z[1]))
    if os.environ.get('SWAP'):
        # a glyph that claims pen pixels another glyph of the same place does without, the other
        # fitting the clean ink as exactly: the leaner one (an "o" the pen crosses is no "e")
        sw = []
        for f in found:
            sc, nT, xx, yy, T, op, ex, on_ = f
            best = f
            for g2 in found:
                if abs(g2[2] - xx) > 1 or abs(g2[3] - yy) > 1 or g2[5] >= best[5] - 2: continue
                if abs(g2[4].shape[0] - T.shape[0]) > 1 or abs(g2[4].shape[1] - T.shape[1]) > 1: continue
                if g2[6] >= ex - 0.02 and g2[7] >= best[7] + int(os.environ.get("MORE", 2)): best = g2
            sw.append((sc,) + best[1:])
        found = sw
    found = [f[:5] for f in found]
    if os.environ.get('DBG'):
        dx, dy = map(int, os.environ['DBG'].split(','))
        for sc, nT, xx, yy, T in found[:400]:
            if x0 + xx <= dx < x0 + xx + T.shape[1] and y0 + yy <= dy < y0 + yy + T.shape[0]:
                print('cand at', x0 + xx, y0 + yy, T.shape, 'score %.3f' % sc, 'n', int(nT))
                print('\n'.join(''.join('#' if v else '.' for v in r) for r in T))
    for sc, nT, xx, yy, T in found:
        th_, tw_ = T.shape
        if (cover[yy:yy + th_, xx:xx + tw_] & T).sum() > 0.25 * nT: continue  # mostly placed already
        cover[yy:yy + th_, xx:xx + tw_] |= T.astype(np.uint8)
    cover &= ink[y0:y1, x0:x1]
    own = lS[y0:y1, x0:x1] == s
    if (own & (cover == 0)).sum() < 0.3 * own.sum(): continue     # the font explains the line: print
    p = (ink[y0:y1, x0:x1] > 0) & line & (cover == 0)
    pen[y0:y1, x0:x1] |= p.astype(np.uint8); prt[y0:y1, x0:x1] |= cover
    regs.append((x0, y0, x1, y1))
np.save(os.environ.get('PEN', '/dev/null.npy'), pen) if os.environ.get('PEN') else None
out = img.copy(); out[pen > 0] = (0, 0, 255); out[(prt > 0) & (pen == 0)] = (0, 160, 0)
er = img.copy(); er[pen > 0] = (255, 255, 255)
rows = [(898, 928), (973, 1003), (1125, 1152)]
cv2.imwrite(sys.argv[2], cv2.resize(np.vstack([np.vstack([img[a:b, 30:700], out[a:b, 30:700], er[a:b, 30:700]]) if os.environ.get('FULL') else er[a:b, 30:700] for a, b in rows]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
