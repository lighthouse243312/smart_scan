# fvdbg.py <page> x0 y0 x1 y1 (label coords) [WORK]: candidate stats of fvx pieces in a box
import numpy as np, cv2, sys
sys.path.insert(0, "."); from fontvote import Font, corr
from label_real import ruled_lines
p = sys.argv[1]; box = list(map(int, sys.argv[2:6])); WORK = int(sys.argv[6]) if len(sys.argv) > 6 else 0
img = cv2.imread("../real/batch3/" + p + ".png"); mask = cv2.imread("work/scratchpad/eval3/fsx/" + p + ".png", -1)
if WORK:
    k = WORK / max(img.shape[:2]); sz = (round(img.shape[1] * k), round(img.shape[0] * k))
    img = cv2.resize(img, sz, interpolation=cv2.INTER_AREA); mask = cv2.resize(mask, sz, interpolation=cv2.INTER_NEAREST)
hw = mask[..., 3] > 0; pr = mask[..., 0] > 127
g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)); ink = cv2.subtract(bg, g) > 40
lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32); C = cv2.blur(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), (3, 3))
rules = cv2.dilate(ruled_lines(ink).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
font = Font(pr & ~hw & ink & ~rules); print("th", font.th, len(font.bank))
s = img.shape[0] / 1536; x0, y0, x1, y1 = [int(v * s) for v in box]
n, l, st, _ = cv2.connectedComponentsWithStats((ink & ~rules & (C < 8)).astype(np.uint8), connectivity=8)
for i in np.unique(l[y0:y1, x0:x1]):
    if i == 0: continue
    x, y, w, h, a = st[i]; pc = l[y:y + h, x:x + w] == i; fh = hw[l == i].mean()
    print(i, x, y, w, h, a, "fh%.2f" % fh, "corr%.3f" % corr(font, pc, w, h), font.in_line(x, y, w, h))
