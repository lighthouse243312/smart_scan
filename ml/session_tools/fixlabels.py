"""batch3 label repair. Rule 1: coloured ink with the page's own pen hue is handwriting. Rule 2: a
neutral piece labelled handwriting whose shape repeats elsewhere among the page's neutral ink
(same size, 24x24 correlation > 0.9) is print."""
import sys, os, glob, numpy as np, cv2
ML = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/"
OUT = ML + "real/batch3/labels_fixed/"
def shape(m, n=24):
    v = cv2.resize(m.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA).ravel()
    v -= v.mean(); s = np.linalg.norm(v); return v / s if s > 0 else v
rep = []
for f in sorted(glob.glob(ML + "real/batch3/labels/*.npz")):
    p = os.path.basename(f)[:-4]; d = dict(np.load(f)); img = d["image"]; y = d["y"].copy(); v = d["valid"].copy()
    yh = (y & 2) > 0; yp = (y & 1) > 0
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab).astype(np.float32)
    A = cv2.blur(lab[..., 1] - 128, (3, 3)); B = cv2.blur(lab[..., 2] - 128, (3, 3)); C = np.hypot(A, B)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ink = yh | yp
    # --- rule 1: the page's pen hue from coloured handwriting pieces
    n, l, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    cnt = np.maximum(1, np.bincount(l.ravel(), minlength=n))
    mA = np.bincount(l.ravel(), A.ravel(), n) / cnt; mB = np.bincount(l.ravel(), B.ravel(), n) / cnt; mC = np.hypot(mA, mB)
    fh = np.bincount(l.ravel(), yh.ravel().astype(float), n) / cnt
    pens = [i for i in range(1, n) if fh[i] > 0.8 and mC[i] > 12 and st[i, 4] >= 20]
    added = 0
    if pens:
        hues = np.array([np.arctan2(mB[i], mA[i]) for i in pens]); w = np.array([st[i, 4] for i in pens], float)
        # up to two pen hues (a writing pen and a marking pen)
        hist, edges = np.histogram(hues, bins=36, range=(-np.pi, np.pi), weights=w)
        peaks = [edges[k] + np.pi / 36 for k in np.argsort(-hist)[:2] if hist[k] > 0.15 * w.sum()]
        for i in range(1, n):
            if fh[i] > 0.5 or mC[i] < 14 or st[i, 4] < 15: continue
            x, yy, ww, hh, a = st[i]
            if a > 0.35 * ww * hh and ww * hh > 400: continue          # dense colour block: picture
            hue = np.arctan2(mB[i], mA[i])
            if any(abs((hue - pk + np.pi) % (2 * np.pi) - np.pi) < 0.35 for pk in peaks):
                m = (l == i); y[m] = (y[m] & np.uint8(254)) | np.uint8(2); v[m] |= 2; added += int(m.sum())
    # --- rule 2: neutral pieces labelled handwriting that repeat on the page
    yh = (y & 2) > 0
    neutral_hw = yh & (C < 6) & (gray < 170)
    allneutral = (yh | ((y & 1) > 0)) & (C < 6)
    n2, l2, s2, _ = cv2.connectedComponentsWithStats(allneutral.astype(np.uint8), connectivity=8)
    shapes = {}
    for i in range(1, n2):
        x, yy, ww, hh, a = s2[i]
        if a < 30 or ww < 6 or hh < 6: continue
        shapes[i] = (ww, hh, shape(l2[yy:yy + hh, x:x + ww] == i))
    removed = 0
    hwf = np.bincount(l2.ravel(), neutral_hw.ravel().astype(float), n2) / np.maximum(1, np.bincount(l2.ravel(), minlength=n2))
    for i, (ww, hh, sv) in shapes.items():
        if hwf[i] < 0.5: continue
        twin = False
        for j, (w2, h2, s2v) in shapes.items():
            if j == i or abs(w2 - ww) > 0.15 * ww + 1 or abs(h2 - hh) > 0.15 * hh + 1: continue
            if float(sv @ s2v) > 0.9: twin = True; break
        if twin:
            m = (l2 == i) & yh; y[m] = (y[m] & np.uint8(253)) | np.uint8(1); v[m] |= 1; removed += int(m.sum())
    # rule 2b: a neutral piece labelled handwriting with a twin in the page's printed font (16x16
    # shape > 0.95, same size) is a printed letter the pen circled or ticked: print
    sys.path.insert(0, "/Users/dangnguyen/Downloads/Projects/smart scan/ml/session_tools")
    from fontvote import Font
    yh = (y & 2) > 0; yp = (y & 1) > 0
    font = Font(yp & ~yh & (C < 10))
    darkn = (gray < 160) & (C < 12) & yh
    n5, l5, s5, _ = cv2.connectedComponentsWithStats(darkn.astype(np.uint8), connectivity=8)
    twin_px = 0
    for i in range(1, n5):
        x, yy, ww, hh, a5 = s5[i]
        if a5 < 15 or hh > 1.6 * font.th or ww > 2 * font.th: continue
        pc = l5[yy:yy + hh, x:x + ww] == i
        okd = (np.abs(font.dims[:, 1] - hh) <= 0.15 * hh + 1) & (np.abs(font.dims[:, 0] - ww) <= 0.2 * ww + 1) if len(font.dims) else np.zeros(0, bool)
        from fontvote import shape as _shape
        corr = float((font.bank[okd] @ _shape(pc)).max()) if okd.any() else 0.0
        inl = font.in_line(x, yy, ww, hh)
        m = (l5 == i)
        if corr > 0.95 or (inl and corr > 0.85):
            y[m] = (y[m] & np.uint8(253)) | np.uint8(1); v[m] |= np.uint8(1); twin_px += int(m.sum())
        elif inl:
            v[m] = 0
    removed += twin_px
    # rule 3: inside a neutral piece that is mostly print, a neutral stretch labelled handwriting has
    # no evidence (no colour, no repeat): unscored for both channels
    yh = (y & 2) > 0; yp = (y & 1) > 0
    neu = (yh | yp) & (C < 6)
    # ruled lines (answer lines, boxes) are not letters: a pen answer sitting on its line is judged alone
    sys.path.insert(0, ML); from label_real import ruled_lines
    neu &= ~(cv2.dilate(ruled_lines(yh | yp).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    n3, l3 = cv2.connectedComponents(neu.astype(np.uint8), connectivity=8)
    c3 = np.maximum(1, np.bincount(l3.ravel(), minlength=n3))
    f3 = np.bincount(l3.ravel(), (yh & neu).ravel().astype(float), n3) / c3
    mixed = ((f3 > 0) & (f3 < 0.5))[l3] & yh & neu
    bp = ML + "real/batch3/brush/" + p + ".png"
    if os.path.exists(bp):
        b = cv2.imread(bp, cv2.IMREAD_UNCHANGED)
        if b.shape[:2] != mixed.shape: b = cv2.resize(b, (mixed.shape[1], mixed.shape[0]), interpolation=cv2.INTER_NEAREST)
        mixed &= ~(b[..., 3] > 0)
    # rule 4: a large neutral piece wholly labelled handwriting (a printed clock, frame, picture) has
    # no colour evidence either: unscored
    n4, l4, s4, _ = cv2.connectedComponentsWithStats(neu.astype(np.uint8), connectivity=8)
    hs = sorted(s4[i, 3] for i in range(1, n4) if s4[i, 4] >= 15 and 6 <= s4[i, 3] <= 60 and s4[i, 2] <= 2 * s4[i, 3])
    th = hs[len(hs) // 2] if hs else 20
    big = np.zeros(n4, bool); big[1:] = np.maximum(s4[1:, 2], s4[1:, 3]) > 4 * th
    f4 = np.bincount(l4.ravel(), (yh & neu).ravel().astype(float), n4) / np.maximum(1, np.bincount(l4.ravel(), minlength=n4))
    mixed |= (big & (f4 >= 0.5))[l4] & yh & neu
    if os.path.exists(bp): mixed &= ~(b[..., 3] > 0)
    v[mixed] = 0
    unscored = int(mixed.sum())
    d["y"] = y; d["valid"] = v
    np.savez_compressed(OUT + p + ".npz", **d)
    rep.append((p, added, removed, unscored))
    print(f"{p}: colour->hw {added:6d}   repeated neutral hw->print {removed:6d}   neutral hw in print piece unscored {unscored:6d}", flush=True)
