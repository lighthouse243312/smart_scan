# StrikeExplain the way the app runs it: the page and the device mask at the working size (long side 1600,
# INTER_AREA / INTER_NEAREST), the sxd change made there, the result scaled back up nearest like
# WorkingSize.resizeMask -> eval3/<base>_s16
import os, sys, numpy as np, cv2
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); import sx
B = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/"; E = D + "/work/scratchpad/eval3/"
base = sys.argv[1]; os.makedirs(E + base + "_s16", exist_ok=True)
def one(f):
    full = cv2.imread(B + f); H, W = full.shape[:2]; s = 1600 / max(H, W); w, h = round(W * s), round(H * s)
    img = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.imread(E + base + "/" + f, cv2.IMREAD_UNCHANGED); mh, mw = m.shape[:2]
    ms = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    A, Bp, G = ms[..., 3] > 0, ms[..., 0] > 0, ms[..., 1] > 0
    pen, cov, lines = sx.explain(img, printMask=((Bp | G) & ~A).astype(np.uint8), withLines=True)
    near = cv2.dilate(pen, np.ones((7, 7), np.uint8)) > 0
    rm = (cov > 0) & near & ~(pen > 0) & ~(cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0)
    up = lambda a: cv2.resize(a.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST) > 0
    a = ((m[..., 3] > 0) | up(pen > 0)) & ~up(rm)
    o = m.copy(); o[..., 3] = np.where(a, np.maximum(m[..., 3], 160), 0).astype(np.uint8)
    cv2.imwrite(E + base + "_s16/" + f, o); return f[:-4], int(((pen > 0) & ~A).sum())
if __name__ == "__main__":
    from multiprocessing import Pool
    cv2.setNumThreads(1)
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        for r in pool.imap_unordered(one, sorted(os.listdir(E + base))): print(*r, flush=True)
