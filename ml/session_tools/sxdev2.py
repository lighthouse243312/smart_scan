# StrikeExplain prototype: straight lines through print, separated from the letters by the page's own
# printed font. Returns (pen, cover): pen = ink of the lines no glyph explains; cover = glyph-explained ink.
import numpy as np, cv2
WHYX = []

def trace(I, own, cover, th, EXT, STEM=0.0):
    # follow a line's ink from its run out to EXT text heights past each end and through the gaps inside
    ys, xs = np.nonzero(own); k, c = np.polyfit(xs, ys, 1); hh, ww = I.shape
    thick = max(1, int(round(own.sum() / max(1, len(np.unique(xs))))))
    out = np.zeros(I.shape, bool); xa, xb = xs.min(), xs.max(); has = own.any(0)
    drift = max(2, 0.25 * th)
    def walk(cols, gaps):
        cy = None; gap = 0; stem = 0
        for cx in cols:
            if cx < 0 or cx >= ww: break
            if has[cx]: cy = None; gap = 0; continue
            py = k * cx + c; y0 = int(round(py)) if cy is None else cy
            hit = [y0 + o for o in (0, -1, 1) if 0 <= y0 + o < hh and I[y0 + o, cx]]
            if not hit:
                gap += 1
                if gap > gaps: return
                continue
            yy = hit[0]; a = b = yy
            while a > 0 and I[a - 1, cx]: a -= 1
            while b < hh - 1 and I[b + 1, cx]: b += 1
            if abs(yy - py) > drift: return   # off the line
            if b - a + 1 > thick + (2 if gaps else 0):
                # a letter's stem: past the ends, the pen may cross a letter the font explains to go on
                stem += 1
                if gaps or not cover[yy, cx] or stem > STEM * th: return
                continue
            gap = 0; cy = yy; stem = 0
            for r in range(a, b + 1):
                if not cover[r, cx]: out[r, cx] = True
    # past the ends the ink runs on unbroken (a gap there is the paper before the next mark)
    walk(range(xa - 1, xa - 1 - int(EXT * th), -1), 0); walk(range(xb + 1, xb + 1 + int(EXT * th)), 0)
    # gaps inside the run
    xi = xa
    while xi <= xb:
        if has[xi]: xi += 1; continue
        xj = xi
        while xj <= xb and not has[xj]: xj += 1
        walk(range(xi, xj), 2); xi = xj
    return out

def explain(img, BAND=5, HB=1, HIT=0.97, RD=1, EX=0.1, EXACT=0.8, MORE=2, SB=1, maxLen=12, printMask=None, THRU=0.3, DENSE=0.3, ALIGN=0.6, LIFT=-0.05, SHOW=0.4, RULE=10, BOLD=1.2, BAND0=0.2, BAND1=0.85, CURVE=0.35, ONE=0.9, RULELEN=14, GAP=0.5, BASE=0.0, CHROMA=8, MINLEN=2.0, RULED=1.0, ULINE=0.15, MIXED=0.2, EXT=0.0, FEET=3, ALLMIN=3, DEEP=0.0, GB=0.5, GB2=0.0, NB=4, NR=3.0, HWX=0.0, STEM=0.0, DBG=False, withLines=False):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); H, W = g.shape
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    ink = ((bg.astype(int) - g) > 60).astype(np.uint8)
    n, l, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    hs = sorted(st[k][3] for k in range(1, n) if st[k][4] >= 15 and st[k][3] < H / 20)
    if not hs: return np.zeros_like(ink), np.zeros_like(ink)
    th = hs[len(hs) // 2]
    L = int(round(1.6 * th)); seg = np.zeros_like(ink)
    for a in np.arange(-12, 12.1, 2):
        k = np.zeros((L + 2, L + 2), np.uint8); c = (L + 1) / 2; t = np.tan(np.radians(a))
        for x in range(L): k[int(round(c + (x - c) * t)), x] = 1
        seg |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)
    segD = cv2.dilate(seg, np.ones((3, 3), np.uint8))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32)
    chroma = cv2.blur(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), (3, 3))
    # printed rules and frame edges: long nearly level runs of ink once small breaks are bridged
    rules = np.zeros_like(ink); bridged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    LR = int(RULELEN * th)
    for a in (-2, -1, 0, 1, 2):
        k = np.zeros((LR // 20 * 2 + 3, LR), np.uint8); c = k.shape[0] // 2; t = np.tan(np.radians(a))
        for x in range(LR): k[int(round(c + (x - LR / 2) * t)), x] = 1
        rules |= cv2.morphologyEx(bridged, cv2.MORPH_OPEN, k)
    rules = cv2.dilate(rules, np.ones((3, 3), np.uint8)) & ink
    def shp(m):
        v = cv2.resize(m.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).ravel(); return v / (np.linalg.norm(v) + 1e-6)
    cand = []; lets = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < 12 or h < 0.4 * th or h > 1.7 * th or w > 2.2 * th: continue
        m = (l[y:y + h, x:x + w] == k)
        if (segD[y:y + h, x:x + w] & m).any(): continue
        if printMask is not None and (printMask[y:y + h, x:x + w][m] > 0).mean() < 0.5: continue
        cand.append((w, h, shp(m), m)); lets.append((x, y + h - 1))
    bank = []
    V = np.array([c[2] for c in cand]) if cand else np.zeros((0, 256))
    for i, (w, h, v, m) in enumerate(cand):
        sim = V @ v
        tw = sum(1 for j in np.nonzero(sim > 0.93)[0] if j != i and abs(cand[j][0] - w) <= 1 and abs(cand[j][1] - h) <= 1)
        if tw >= 2 and not any(abs(b.shape[1] - w) <= 1 and abs(b.shape[0] - h) <= 1 and shp(b) @ v > 0.97 for b in bank): bank.append(m)
    def weight(m):
        d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 3); return 2 * d.max()
    if not bank: return np.zeros_like(ink), np.zeros_like(ink)
    ws = np.array([weight(b) for b in bank]); wm = np.median(ws)
    def mweight(m):
        m = np.pad(m.astype(np.uint8), 1); dt = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        sk = (m > 0) & (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))); return 2 * np.median(dt[sk])
    bank = [b for b, x in zip(bank, ws) if abs(x - wm) <= 0.25 * wm]
    def awidth(m):
        # stroke width as 2 x area / perimeter: steady where a distance map only gives a few values
        m = np.pad(m.astype(np.uint8), 1); cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        return 2 * m.sum() / max(1.0, sum(cv2.arcLength(c, True) for c in cs))
    wbank = np.median([awidth(b) for b in bank])
    prep = []
    for T in bank:
        Tf = T.astype(np.float32); nT = Tf.sum()
        hull = np.zeros(T.shape, np.uint8); cs, _ = cv2.findContours(T.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cs))], 1)
        R = ((hull > 0) & (cv2.dilate(T.astype(np.uint8), np.ones((RD, RD), np.uint8)) == 0)).astype(np.float32)
        prep.append((T, Tf, nT, R))
    lets = np.array(lets, float).reshape(-1, 2)
    def nbr(foot, xa, xb):
        # print letters standing on this baseline, off any line, within reach
        return int(((np.abs(lets[:, 1] - foot) <= max(2, 0.12 * th)) & (lets[:, 0] >= xa) & (lets[:, 0] <= xb)).sum())
    nS, lS, sS, _ = cv2.connectedComponentsWithStats(seg, connectivity=8)
    pen = np.zeros_like(ink); prt = np.zeros_like(ink); lines = np.zeros_like(ink)
    for s in range(1, nS):
        x, y, w, h, a = sS[s]
        if w > maxLen * th or max(w, h) < max(L, MINLEN * th): continue   # a strike runs past a letter or two
        if (rules[y:y + h, x:x + w][lS[y:y + h, x:x + w] == s] > 0).mean() > 0.5: continue
        # coloured ink is the colour step's; this one is for neutral pens (black, pencil) only
        cs_ = chroma[y:y + h, x:x + w][lS[y:y + h, x:x + w] == s]
        if np.median(cs_) >= CHROMA: continue
        # ...nor a coloured pen stroke run into a printed line (a red curl under a word joining its underline)
        if (cs_ >= CHROMA).mean() >= MIXED: continue
        # a hand strike is straight; a printed arc (a clock face, a bracket) bends
        ys0, xs0 = np.nonzero(lS[y:y + h, x:x + w] == s)
        if len(xs0) > 3 and np.ptp(xs0) > 0:
            r0 = ys0 - np.polyval(np.polyfit(xs0, ys0, 1), xs0)
            if np.abs(r0).max() > CURVE * th: continue
        else: r0 = np.zeros(1)
        # ruler-straight: a printed line (a hand line wavers by a pixel or two)
        ruled = np.abs(r0).max() <= RULED
        # a piece of a long printed rule (an answer line the writing breaks up): the ink runs on
        # along the same line well past both ends; a pen stroke stops
        ys_, xs_ = np.nonzero(lS[y:y + h, x:x + w] == s)
        if len(xs_) > 1:
            k_, c_ = np.polyfit(xs_ + x, ys_ + y, 1)
            thick = h if w > 0 and h < 0.5 * th else max(2, int(round(len(xs_) / max(1, np.ptp(xs_) + 1))))
            # follow the line out from each end, 1 px of drift a step (a photographed rule bends)
            run = 0; tot = 0; one = False
            for x_, dx in ((x, -1), (x + w - 1, 1)):
                cy = int(round(k_ * x_ + c_)); r_ = n_ = 0
                for i in range(1, RULE * th + 1):
                    cx = x_ + dx * i
                    if cx < 0 or cx >= W: break
                    n_ += 1
                    hits = [cy + o for o in (0, -1, 1) if 0 <= cy + o < H and ink[cy + o, cx]]
                    if hits:
                        cy = hits[0]; a_ = b_ = cy
                        while a_ > 0 and ink[a_ - 1, cx]: a_ -= 1
                        while b_ < H - 1 and ink[b_ + 1, cx]: b_ += 1
                        if b_ - a_ + 1 <= max(thick + 2, 0.4 * th): r_ += 1   # thin like a rule, not a letter's stem
                run += r_; tot += n_
                one |= n_ >= 3 * th and r_ >= ONE * n_   # a frame's edge runs on to one side only
            if (tot and run >= 0.7 * tot) or one: continue
        x0, x1 = max(0, x - th), min(W, x + w + th); y0, y1 = max(0, y - int(1.2 * th)), min(H, y + h + int(1.2 * th))
        I = ink[y0:y1, x0:x1].astype(np.float32); sg = seg[y0:y1, x0:x1]; onl = sg > 0
        clean = (cv2.dilate(sg, np.ones((BAND, BAND), np.uint8)) == 0).astype(np.float32)
        cleanH = (cv2.dilate(sg, np.ones((HB, HB), np.uint8)) == 0).astype(np.float32)
        Is = I * (cv2.dilate(sg, np.ones((SB, SB), np.uint8)) == 0)
        Id = cv2.dilate(I, np.ones((3, 3), np.uint8)) * cleanH; Ie = I * cleanH
        cover = np.zeros(I.shape, np.uint8); found = []
        for T, Tf, nT, R in prep:
            if T.shape[0] > I.shape[0] or T.shape[1] > I.shape[1]: continue
            den = cv2.matchTemplate(cleanH, Tf, cv2.TM_CCORR)
            exact = cv2.matchTemplate(Ie, Tf, cv2.TM_CCORR) / np.maximum(den, 1)
            hit = np.where((den >= 0.5 * nT) & (exact >= EXACT), cv2.matchTemplate(Id, Tf, cv2.TM_CCORR) / np.maximum(den, 1), 0)
            extra = cv2.matchTemplate(I * clean, R, cv2.TM_CCORR) / max(1, R.sum())
            ok = (hit >= HIT) & (extra <= EX)
            if not ok.any(): continue
            offn = cv2.matchTemplate(Is, Tf, cv2.TM_CCORR); onpen = cv2.matchTemplate(onl.astype(np.float32), Tf, cv2.TM_CCORR)
            for yy, xx in zip(*np.nonzero(ok)):
                found.append((hit[yy, xx] - 3 * extra[yy, xx], nT, xx, yy, T, onpen[yy, xx], exact[yy, xx], offn[yy, xx]))
        found.sort(key=lambda z: (-round(z[0], 2), -z[1]))
        sw = []
        for f in found:
            sc, nT, xx, yy, T, op, ex, on_ = f; best = f
            for g2 in found:
                if abs(g2[2] - xx) > 1 or abs(g2[3] - yy) > 1 or g2[5] >= best[5] - 2: continue
                if abs(g2[4].shape[0] - T.shape[0]) > 1 or abs(g2[4].shape[1] - T.shape[1]) > 1: continue
                if g2[6] >= ex - 0.02 and g2[7] >= best[7] + MORE: best = g2
            sw.append((sc,) + best[1:])
        thru = np.zeros(I.shape[1], bool); own = lS[y0:y1, x0:x1] == s; feet = []; boxed = np.zeros(I.shape[1], bool); allfeet = []
        # pictures and filled boxes are dense with ink; a line of text is mostly paper
        if I.mean() > DENSE: continue
        # bold print: its strokes are thicker than the body font's, and the bank holds no bold letter
        rest = (I > 0) & (cv2.dilate(sg, np.ones((5, 5), np.uint8)) == 0)
        if printMask is not None: rest &= printMask[y0:y1, x0:x1] > 0   # the print's strokes, not the pen's
        if rest.sum() > 20 and awidth(rest) > BOLD * wbank: continue
        for sc, nT, xx, yy, T, *_ in sw:
            th_, tw_ = T.shape
            if (cover[yy:yy + th_, xx:xx + tw_] & T).sum() > 0.25 * nT: continue
            cover[yy:yy + th_, xx:xx + tw_] |= T.astype(np.uint8)
            boxed[xx + 1:xx + tw_ - 1] = True
            if printMask is None or (printMask[y0 + yy:y0 + yy + th_, x0 + xx:x0 + xx + tw_][T] > 0).mean() >= 0.5:
                allfeet.append(yy + np.nonzero(T.any(1))[0][-1])
            # columns where the line runs through the middle of this glyph's body
            b0, b1 = yy + int(BAND0 * th_), yy + int(np.ceil(BAND1 * th_))
            # only letters the mask holds as print bear witness (written letters match the font too)
            if printMask is not None and (printMask[y0 + yy:y0 + yy + th_, x0 + xx:x0 + xx + tw_][T] > 0).mean() < 0.5: continue
            if own[b0:b1, xx:xx + tw_].any():
                thru[xx:xx + tw_] |= own[b0:b1, xx:xx + tw_].any(0)
                rows = np.nonzero(T.any(1))[0]; feet.append(yy + rows[-1])
        cover &= ink[y0:y1, x0:x1]
        # a strike-through crosses print: most of its length lies inside letters' bodies
        # (pictures, frames and rules match no glyph; an underline runs below them)
        cols = own.any(0)
        if DBG: print("  feet", x, y, "thru %d/%d" % ((thru & cols).sum(), cols.sum()), "feet", feet, "all", allfeet)
        if (thru & cols).sum() < THRU * cols.sum(): continue
        # ...and letters of one printed line, standing on one baseline
        if len(feet) < FEET: continue
        f = np.array(feet); tl = max(2, 0.12 * th)
        # the letters it crosses stand on one baseline: their own (three or more), or the print letters'
        # around them (a short strike crosses one or two)
        own_ok = len(f) >= 3 and (np.abs(f - np.median(f)) <= tl).sum() >= max(3, ALIGN * len(f))
        fa = np.median(allfeet) if len(allfeet) else 0
        all_ok = FEET < 3 and len(allfeet) >= 3 and (np.abs(f - fa) <= tl).sum() >= max(FEET, ALIGN * len(f)) and (np.abs(np.array(allfeet) - fa) <= tl).sum() >= 3
        if not (own_ok or all_ok): continue
        if_ = np.abs(f - np.median(f)) <= tl if own_ok else np.abs(f - fa) <= tl
        # above the baseline: an underline or a printed rule runs at the letters' feet
        ly = np.nonzero(own)[0]
        if DBG: print('line', x, y, w, h, 'ly %.1f' % np.median(ly), 'feet', sorted(f.tolist()), 'th', th)
        if np.median(ly) > np.median(f[if_]) - LIFT * th: continue
        # the line's baseline from every print letter around (a crossed "y" or "g" hangs below it):
        # an underline runs under it, a strike above
        af = np.array(allfeet); base = np.median(af) if len(af) >= 3 else np.median(f[if_])
        # through the letters' bodies, well clear of their feet (a low line would cross into tails)
        stem = STEM if np.median(ly) <= base - 0.3 * th else 0.0
        if DBG: print('  base', base, 'ly', np.median(ly))
        if np.median(ly) > base - BASE * th: continue
        # at the baseline itself: a low hand strike, or a printed underline the letters stand on
        if ruled and np.median(ly) > base - ULINE * th: continue
        if (own & (cover == 0)).sum() < 0.3 * own.sum(): continue
        hwline = HWX > 0 and printMask is not None and (printMask[y0:y1, x0:x1][own] == 0).mean() >= HWX
        def hwx():
            # a strike the steps before already took for pen, failed here only because it shows little
            # beside them: its ends and bends, which they left as print
            ln = cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ext = ((ink[y0:y1, x0:x1] > 0) & ln & (cover == 0)) | trace(ink[y0:y1, x0:x1], own, cover, th, EXT, stem)
            ext &= printMask[y0:y1, x0:x1] > 0
            pen[y0:y1, x0:x1] |= ext.astype(np.uint8); WHYX.append((x, y, int(ext.sum())))
        # this line only: its window may hold other lines (a frame's edge) that were not judged here
        line = cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        p = (ink[y0:y1, x0:x1] > 0) & line & (cover == 0)
        # the pen shows along most of its length (between letters, past their strokes); crumbs
        # left inside bold print do not
        if DBG: print('  show %.2f' % ((p & own).any(0).sum() / cols.sum()), 'at', x, y)
        if (p & own).any(0).sum() < SHOW * cols.sum():
            if hwline: hwx()
            continue
        shown = (p & own).any(0)
        if EXT > 0:
            # the strike's own ink past the straight run the opening found: its ends and the bends between,
            # followed along the line while it stays thin (a letter's stem stops it) and no letter explains it
            ext = trace(ink[y0:y1, x0:x1], own, cover, th, EXT, stem)
            p |= ext; line |= ext; shown = shown | ext.any(0)
        # ...and between or beyond the letters: two "e"s side by side make a level run of crossbars
        free = ~boxed
        if printMask is not None:
            # a gap is open paper above and below the line: no print stroke stands in that column
            # (a capital the bank lacks, "B", is not boxed but its stems still stand there)
            band_ = (np.abs(np.arange(I.shape[0])[:, None] - np.median(np.nonzero(own)[0])) <= GB * th)
            other = (printMask[y0:y1, x0:x1] > 0) & ~line & band_
            free &= ~other.any(0)
        # ...or, a short strike inside a word, deep inside the letters: the pen runs through their open
        # parts, two pixels or more off any stroke a letter explains (a mismatch only frays a letter's edge)
        deep = (p & (cv2.dilate(cover, np.ones((5, 5), np.uint8)) == 0)).any(0)
        if DBG: print("  gap", x, y, int(shown.sum()), int((shown & free).sum()), int(free.sum()), "need %.1f" % (GAP * th), "deep", int(deep.sum()), int(cols.sum()))
        if (shown & free).sum() < GAP * th:
            # inside a word the pen may show only between letters' strokes: in a line of text, take open
            # paper as no other print within GB2 text heights of the line
            if GB2 <= 0 or nbr(y0 + base, x0 - NR * th, x1 + NR * th) < NB:
                if hwline: hwx()
                continue
            band2 = (np.abs(np.arange(I.shape[0])[:, None] - np.median(np.nonzero(own)[0])) <= GB2 * th)
            free2 = ~boxed & ~((printMask[y0:y1, x0:x1] > 0) & ~line & band2).any(0)
            if (shown & free2).sum() < GAP * th:
                if hwline: hwx()
                continue
        pen[y0:y1, x0:x1] |= p.astype(np.uint8); prt[y0:y1, x0:x1] |= cover
        lines[y0:y1, x0:x1] |= line.astype(np.uint8)
    return (pen, prt, lines) if withLines else (pen, prt)
