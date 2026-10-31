# sxvar.py <base> <out> [K=V ...]: sxeval16 with sx.explain options -> eval3/<out>
import os, sys, numpy as np, cv2
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); import importlib; sx = importlib.import_module(os.environ.get("SXMOD", "sx"))
B = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/"; E = D + "/work/scratchpad/eval3/"
base, out = sys.argv[1], sys.argv[2]; os.makedirs(E + out, exist_ok=True)
KW = {k: (int(v) if k in ("FEET", "ALLMIN", "NB") else float(v)) for k, v in (a.split("=") for a in sys.argv[3:])}
def one(f):
    full = cv2.imread(B + f); H, W = full.shape[:2]; s = 1600 / max(H, W); w, h = round(W * s), round(H * s)
    img = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.imread(E + base + "/" + f, cv2.IMREAD_UNCHANGED); mh, mw = m.shape[:2]
    ms = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    A, Bp, G = ms[..., 3] > 0, ms[..., 0] > 0, ms[..., 1] > 0
    pen, cov, lines = sx.explain(img, printMask=((Bp | G) & ~A).astype(np.uint8), withLines=True, **KW)
    near = cv2.dilate(pen, np.ones((7, 7), np.uint8)) > 0
    rm = (cov > 0) & near & ~(pen > 0) & ~(cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0)
    # only the pixels that change, at the positions the score samples
    add = ((pen > 0) & ~A); rmv = rm & A
    o = m.copy()
    ys, xs = np.nonzero(add | rmv)
    for y_, x_ in zip(ys, xs):
        ya, yb = int(y_ * mh / h), int(np.ceil((y_ + 1) * mh / h)); xa, xb = int(x_ * mw / w), int(np.ceil((x_ + 1) * mw / w))
        o[ya:yb, xa:xb, 3] = 160 if add[y_, x_] else 0
    cv2.imwrite(E + out + "/" + f, o); return f[:-4], int(add.sum()), int(rmv.sum())
if __name__ == "__main__":
    from multiprocessing import Pool
    cv2.setNumThreads(1)
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        P = os.environ.get("PAGES"); fs = sorted(f for f in os.listdir(E + base) if not P or f[:-4] in P.split(","))
        for r in pool.imap_unordered(one, fs):
            if r[1] or r[2]: print(*r, flush=True)
