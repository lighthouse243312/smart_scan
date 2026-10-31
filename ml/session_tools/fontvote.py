"""FontVote prototype on a pipeline mask: neutral ink pieces judged against the page's printed font."""
import sys, os, numpy as np, cv2
sys.path.insert(0, "/Users/dangnguyen/Downloads/Projects/smart scan/ml")
from label_real import ruled_lines
N = 16
def shape(m):
    v = cv2.resize(m.astype(np.float32), (N, N), interpolation=cv2.INTER_AREA).ravel()
    s = np.linalg.norm(v); return v / s if s > 0 else v
class Font:
    def __init__(self, pure):
        n, l, st, _ = cv2.connectedComponentsWithStats(pure.astype(np.uint8), connectivity=8)
        H = pure.shape[0]
        hs = sorted(st[i, 3] for i in range(1, n) if st[i, 4] >= 20 and st[i, 3] < H / 20)
        self.th = float(hs[len(hs) // 2]) if hs else 20.0
        self.letters = []; bank = []; dims = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 8 or h > 1.6 * self.th: continue
            self.letters.append((x, y, w, h))
            if a < 30 or w < 3 or h < 3 or len(bank) >= 6000: continue
            bank.append(shape(l[y:y + h, x:x + w] == i)); dims.append((w, h))
        self.bank = np.array(bank) if bank else np.zeros((0, N * N)); self.dims = np.array(dims) if dims else np.zeros((0, 2))
        L = np.array(self.letters) if self.letters else np.zeros((0, 4))
        self.L = L
    def twin(self, m, w, h):
        if len(self.bank) == 0 or w < 3 or h < 3: return False
        ok = (np.abs(self.dims[:, 1] - h) <= 0.1 * h + 0.5) & (np.abs(self.dims[:, 0] - w) <= 0.15 * max(w, 3) + 0.5)
        if not ok.any(): return False
        return bool((self.bank[ok] @ shape(m)).max() > 0.95)
    def in_line(self, x, y, w, h):
        th = self.th
        if h < 0.3 * th and w > 0.8 * th: return False
        if len(self.L) == 0: return False
        cx, cy = x + w / 2, y + h / 2; L = self.L
        dx = np.abs(L[:, 0] + L[:, 2] / 2 - cx); dy = np.abs(L[:, 1] + L[:, 3] / 2 - cy)
        line = L[(dx > 0) & (dx < 3 * th) & (dy < 0.6 * th)]
        if len(line) < 2: return False
        top = np.median(line[:, 1]); bot = np.median(line[:, 1] + line[:, 3])
        return y >= top - 0.35 * th and y + h <= bot + 0.45 * th and h <= 1.15 * line[:, 3].max()
def corr(font, pc, w, h):
    if len(font.dims) == 0: return 0.0
    ok = (np.abs(font.dims[:, 1] - h) <= 0.15 * h + 1) & (np.abs(font.dims[:, 0] - w) <= 0.2 * w + 1)
    return float((font.bank[ok] @ shape(pc)).max()) if ok.any() else 0.0
def twin_or_line(font, pc, x, y, w, h):
    c = corr(font, pc, w, h)
    return c > 0.95 or (c > 0.85 and font.in_line(x, y, w, h))
def vote(img_bgr, mask, hwp, rule_a=True, rule_b=True, hw_min=0.3, log=None):
    """mask: BGRA (A hw, B print, G overlap) at img size. Returns the new mask."""
    H, W = img_bgr.shape[:2]
    hw = mask[..., 3] > 0; pr = mask[..., 0] > 127
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    ink = cv2.subtract(bg, g) > 40
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    C = cv2.blur(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), (3, 3))
    neutral = ink & (C < 8)
    rules = cv2.dilate(ruled_lines(ink).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    font = Font(pr & ~hw & ink & ~rules)
    th = font.th
    n, l, st, _ = cv2.connectedComponentsWithStats((neutral & ~rules).astype(np.uint8), connectivity=8)
    cnt = np.maximum(1, np.bincount(l.ravel(), minlength=n))
    fh = np.bincount(l.ravel(), hw.ravel().astype(float), n) / cnt
    mh = np.bincount(l.ravel(), hwp.ravel().astype(float), n) / cnt
    # pen marks bigger than a letter (loops, ticks, strokes): a circled / ticked letter touches one
    nh, lh, sh, _ = cv2.connectedComponentsWithStats(hw.astype(np.uint8), connectivity=8)
    bigpen = np.zeros(nh, bool); bigpen[1:] = np.maximum(sh[1:, 2], sh[1:, 3]) > 2.5 * th
    marks = cv2.dilate((bigpen[lh] & ~neutral_letters_placeholder(lh)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 if False else cv2.dilate(bigpen[lh].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out = mask.copy(); A = B = 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 12: continue
        piece = l[y:y + h, x:x + w] == i
        big = max(w, h) > 5 * th
        # neighbours on the same line: a circled printed letter stands among print, a pen letter among
        # the other letters of its handwritten word (pen marks bigger than a letter left out)
        bx0, bx1 = max(0, x - int(1.2 * th)), min(W, x + w + int(1.2 * th)); by0, by1 = y, y + h
        side = np.ones((by1 - by0, bx1 - bx0), bool); side[:, x - bx0:x - bx0 + w] = False
        pure_n = (pr & ~hw & ink)[by0:by1, bx0:bx1][side].sum()
        hw_n = (hw & ink & ~marks)[by0:by1, bx0:bx1][side].sum()
        among_print = pure_n > 1.5 * hw_n
        # a straight thin stroke (horizontal, diagonal or vertical) among print is the pen crossing it:
        # its own case, kept as handwriting — never restored as a letter
        ys_, xs_ = np.nonzero(piece)
        if len(xs_) >= 5:
            cov = np.cov(np.stack([xs_, ys_]).astype(float)); ev = np.sort(np.linalg.eigvalsh(cov))
            elong = np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6))
        else: elong = 1.0
        stroke_case = elong >= 3.0
        near_mark = (marks[y:y + h, x:x + w] & ~piece).any() or (marks[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2].sum() > piece.sum())
        if rule_a and fh[i] > 0.5 and not big and h <= 1.6 * th and w <= 2.5 * th and near_mark and among_print and not stroke_case and twin_or_line(font, piece, x, y, w, h):
            m = l == i; out[m, 3] = 0; out[m, 0] = 255; A += a
        elif rule_b and fh[i] < 0.1 and not big and h >= 0.35 * th and mh[i] >= hw_min:
            if font.twin(piece, w, h) or font.in_line(x, y, w, h): continue
            if a > 0.45 * w * h and w * h > 4 * th * th: continue      # solid block: picture
            m = l == i; out[m, 3] = 255; out[m, 0] = 0; B += a
    if log is not None: log.append((A, B, th))
    return out
