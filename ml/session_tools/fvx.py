# fvx.py <base> <out> [STRICT] : FontVote rule A without the "pen mark nearby" condition, on a saved mask
# (letter-sized dark neutral piece taken as hw, twin of the page font AND level with the text line,
#  neighbours on its line clearly print) -> print. Writes eval3/<out>/.
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fontvote as fv
from fontvote import Font, corr
from label_real import ruled_lines
def in_line(font, x, y, w, h, up):
    # FontVote's test, with the ascender allowance a parameter: level with the letters around it on the text line
    th = font.th; L = font.L
    if (h < 0.3 * th and w > 0.8 * th) or len(L) == 0: return False
    cx, cy = x + w / 2, y + h / 2
    dx = np.abs(L[:, 0] + L[:, 2] / 2 - cx); dy = np.abs(L[:, 1] + L[:, 3] / 2 - cy)
    line = L[(dx > 0) & (dx < 3 * th) & (dy < 0.6 * th)]
    if len(line) < 2: return False
    top = np.sort(line[:, 1])[len(line) // 2]; bot = np.sort(line[:, 1] + line[:, 3])[len(line) // 2]   # FontProfile.kt's median
    return y >= top - up * th and y + h <= bot + 0.45 * th and h <= 1.15 * line[:, 3].max()
B = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/"; E = os.path.dirname(os.path.abspath(__file__)) + "/work/scratchpad/eval3/"
base, out = sys.argv[1], sys.argv[2]; RIM = int(sys.argv[5]) if len(sys.argv) > 5 else 5; WORK = int(os.environ.get('WORK', '0')); UP = float(os.environ.get('UP', '0.35')); RATIO = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0; TW = float(sys.argv[4]) if len(sys.argv) > 4 else 0.95
os.makedirs(E + out, exist_ok=True)
def one(f):
    p = f[:-4]; img = cv2.imread(B + p + ".png"); mask = cv2.imread(E + base + "/" + f, -1)
    full = mask.shape[:2]
    if WORK:   # the app's working size: image INTER_AREA, mask back to its own samples
        k = WORK / max(img.shape[:2]); sz = (round(img.shape[1] * k), round(img.shape[0] * k))
        img = cv2.resize(img, sz, interpolation=cv2.INTER_AREA); orig = mask; mask = cv2.resize(mask, sz, interpolation=cv2.INTER_NEAREST)
    elif img.shape[:2] != mask.shape[:2]: img = cv2.resize(img, mask.shape[1::-1], interpolation=cv2.INTER_AREA)
    H, W = img.shape[:2]; hw = mask[..., 3] > 0; pr = mask[..., 0] > 127
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)); ink = cv2.subtract(bg, g) > 40
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32); C = cv2.blur(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), (3, 3))
    neutral = ink & (C < 8)
    ln = max(30, max(H, W) // 40); iu = ink.astype(np.uint8)   # FontVote.kt's rules
    rules = cv2.dilate(cv2.morphologyEx(iu, cv2.MORPH_OPEN, np.ones((1, ln), np.uint8)) | cv2.morphologyEx(iu, cv2.MORPH_OPEN, np.ones((ln, 1), np.uint8)), np.ones((3, 3), np.uint8)) > 0
    font = Font(pr & ~hw & ink & ~rules); th = font.th; font.bank = font.bank[:4000]; font.dims = font.dims[:4000]
    n, l, st, _ = cv2.connectedComponentsWithStats((neutral & ~rules).astype(np.uint8), connectivity=8)
    cnt = np.maximum(1, np.bincount(l.ravel(), minlength=n)); fh = np.bincount(l.ravel(), hw.ravel().astype(float), n) / cnt
    o = mask.copy(); A = 0; pp = pr & ~hw & ink
    nh, lh, sh, _ = cv2.connectedComponentsWithStats(hw.astype(np.uint8), connectivity=8)
    big = np.zeros(nh, bool); big[1:] = np.maximum(sh[1:, 2], sh[1:, 3]) > 2.5 * th; marks = big[lh]
    cand = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 12 or fh[i] <= 0.5 or h > 1.6 * th or w > 2.5 * th or h < 0.35 * th or w < 3 or h < 3: continue   # FontProfile.twinScore: 0 under 3 px
        piece = l[y:y + h, x:x + w] == i
        if corr(font, piece, w, h) <= TW or not in_line(font, x, y, w, h, UP): continue
        cand.append(i)
    isc = np.zeros(n, bool); isc[cand] = True; cm = isc[l]
    other = hw & ink & ~cm & ~marks      # pen that is neither a candidate letter nor a big mark
    pen = cv2.dilate((hw & ink & ~cm).astype(np.uint8), np.ones((RIM, RIM), np.uint8)) > 0   # the pen around the letters, and its rim
    # chains: candidates on one line with gaps < 0.6 th
    cand.sort(key=lambda i: st[i, 0]); used = set()
    for i in cand:
        if i in used: continue
        ch = [i]; used.add(i); cy = st[i, 1] + st[i, 3] / 2
        while True:
            x1 = max(st[j, 0] + st[j, 2] for j in ch); nxt = None
            for j in cand:
                if j in used: continue
                if 0 <= st[j, 0] - x1 < 0.6 * th and abs(st[j, 1] + st[j, 3] / 2 - cy) < 0.5 * th: nxt = j; break
            if nxt is None: break
            ch.append(nxt); used.add(nxt)
        x0 = min(st[j, 0] for j in ch); x1 = max(st[j, 0] + st[j, 2] for j in ch)
        y0 = min(st[j, 1] for j in ch); y1 = max(st[j, 1] + st[j, 3] for j in ch)
        bx0, bx1 = max(0, x0 - int(1.2 * th)), min(W, x1 + int(1.2 * th))
        L_ = pp[y0:y1, bx0:x0].sum(); R_ = pp[y0:y1, x1:bx1].sum(); ho = other[y0:y1, bx0:bx1].sum()
        need = 0.3 * th * th / 4
        if not (L_ > need and R_ > need and L_ + R_ > RATIO * ho): continue
        for j in ch:
            x, y, w, h, a = st[j]; m = np.zeros((H, W), bool); m[y:y + h, x:x + w] = l[y:y + h, x:x + w] == j; m &= ~pen
            o[m, 3] = 0; o[m, 2] = 0; o[m, 0] = 255; A += a
    if WORK:   # only the restored pixels go back, at the samples the full mask came from
        ch = cv2.resize(((o[..., 3] == 0) & (mask[..., 3] > 0)).astype(np.uint8), full[::-1], interpolation=cv2.INTER_NEAREST) > 0
        o = orig.copy(); o[ch, 3] = 0; o[ch, 2] = 0; o[ch, 0] = 255
    cv2.imwrite(E + out + "/" + f, o); return p, A
if __name__ == "__main__":
    from multiprocessing import Pool
    cv2.setNumThreads(1)
    with Pool(8) as pool:
        r = pool.map(one, sorted(os.listdir(E + base)))
    print(" ".join("%s:%d" % x for x in r if x[1]))
