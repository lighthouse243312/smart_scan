# Pen maps for relabelling (strike_pen/<page>.npz): StrikeExplain without the colour filter, so a confirmed
# strike keeps its label whatever ink it was drawn in. Run on the pages listed in strike_labels.txt.
import os, sys, numpy as np, cv2
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); import sx
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed_prestrike/"; E = D + "/work/scratchpad/eval3/fv4/"
def one(p):
    old = D + "/strike_pen/" + p + ".npz"
    d = np.load(L + p + ".npz"); img = cv2.cvtColor(d["image"], cv2.COLOR_RGB2BGR); h, w = img.shape[:2]
    m = cv2.imread(E + p + ".png", -1); rs = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST)
    A = rs(m[..., 3]) > 0; B = rs(m[..., 0]) > 0; G = rs(m[..., 1]) > 0
    pen, cov = sx.explain(img, printMask=((B | G) & ~A).astype(np.uint8), CHROMA=999)
    if os.path.exists(old): pen = pen | np.load(old)["pen"]   # keep what earlier rule sets found
    np.savez_compressed(D + "/strike_pen/" + p + ".npz", pen=pen, cov=cov); return p, int(pen.sum())
if __name__ == "__main__":
    from multiprocessing import Pool
    pages = sorted({l.split()[1] for l in open(D + "/strike_labels.txt")}); cv2.setNumThreads(1)
    with Pool(6) as pool:
        for r in pool.imap_unordered(one, pages): print(*r, flush=True)
