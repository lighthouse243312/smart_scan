# Apply the StrikeExplain prototype on top of eval3/<base> masks -> eval3/<base>_sxa (pen added) and
# eval3/<base>_sxb (pen added, glyph-explained ink on the lines given back to print).
import os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__)); import sx
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/session_tools/work/scratchpad/eval3/"
base = sys.argv[1]
for t in ("_sxa", "_sxb", "_sxc", "_sxd"): os.makedirs(E + base + t, exist_ok=True)
def one(f):
    p = f[:-4]; d = np.load(L + p + ".npz"); img = cv2.cvtColor(d["image"], cv2.COLOR_RGB2BGR); h, w = img.shape[:2]
    m = cv2.imread(E + base + "/" + f, cv2.IMREAD_UNCHANGED); mh, mw = m.shape[:2]
    rs = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST)
    A = rs(m[..., 3]) > 0; B = rs(m[..., 0]) > 0; G = rs(m[..., 1]) > 0
    pen, cov, lines = sx.explain(img, printMask=((B | G) & ~A).astype(np.uint8), withLines=True)
    near = cv2.dilate(pen, np.ones((7, 7), np.uint8)) > 0
    # change the full-size mask only where the result changes; a round trip through the label size
    # would drop thin strokes
    # the scorer samples mask pixel (floor(y*mh/h), floor(x*mw/w)) for label pixel (y, x): write those exact
    # pixels so the label-size result reads back unchanged (a plain resize shifts thin strokes by a pixel)
    sy, sx_ = (np.arange(h) * mh // h), (np.arange(w) * mw // w)
    def up(a):
        o = cv2.resize(a.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST) > 0
        o[np.ix_(sy, sx_)] = a > 0; return o
    add = up(pen > 0); rm = up((cov > 0) & near & ~(pen > 0))
    rm1 = up((cov > 0) & (cv2.dilate(pen, np.ones((3, 3), np.uint8)) > 0) & ~(pen > 0))
    # print beside the pen goes back to print; print the pen crosses stays under it (erased, redrawn from G)
    rmd = up((cov > 0) & near & ~(pen > 0) & ~(cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0))
    a0 = m[..., 3] > 0
    for t, a in (("_sxa", a0 | add), ("_sxb", (a0 | add) & ~rm), ("_sxc", (a0 | add) & ~rm1), ("_sxd", (a0 | add) & ~rmd)):
        o = m.copy(); o[..., 3] = np.where(a, np.maximum(m[..., 3], 160), 0).astype(np.uint8)
        cv2.imwrite(E + base + t + "/" + f, o)
    return p, int(pen.sum()), int(((cov > 0) & near & A).sum())

if __name__ == "__main__":
    from multiprocessing import Pool
    cv2.setNumThreads(1)
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        for r in pool.imap_unordered(one, sorted(os.listdir(E + base))): print(*r, flush=True)
