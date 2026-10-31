# Crops of every StrikeExplain line the labels call print (not already hw in fv4), for eye review.
# Writes work/sa/<page>.npz (pen map) and work/sa_montage_<k>.jpg with numbered crops; index in work/sa_index.txt
import os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import sx
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work/"); E = W + "scratchpad/eval3/fv4/"
os.makedirs(W + "sa", exist_ok=True)
def one(f):
    p = f[:-4]; d = np.load(L + p + ".npz"); img = cv2.cvtColor(d["image"], cv2.COLOR_RGB2BGR); h, w = img.shape[:2]
    m = cv2.imread(E + f, -1); rs = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST)
    A = rs(m[..., 3]) > 0; B = rs(m[..., 0]) > 0; G = rs(m[..., 1]) > 0
    pen, cov = sx.explain(img, printMask=((B | G) & ~A).astype(np.uint8))
    np.savez_compressed(W + "sa/" + p + ".npz", pen=pen, cov=cov)
    yp = ((d["y"] & 1) > 0) & ~((d["y"] & 2) > 0); bad = ((pen > 0) & yp & ~A).astype(np.uint8)
    n, l, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(bad, np.ones((5, 5), np.uint8)))
    out = []
    for k in range(1, n):
        x, y, bw, bh, a = st[k]
        if (bad[l == k]).sum() < 15: continue
        X0, Y0, X1, Y1 = max(0, x - 15), max(0, y - 15), min(w, x + bw + 15), min(h, y + bh + 15)
        c = img[Y0:Y1, X0:X1].copy(); o = c.copy(); o[(bad[Y0:Y1, X0:X1] > 0) & (l[Y0:Y1, X0:X1] == k)] = (0, 0, 255)
        out.append((p, k, (X0, Y0, X1, Y1), int(bad[l == k].sum()), np.hstack([c, o])))
    return out
if __name__ == "__main__":
    from multiprocessing import Pool
    cv2.setNumThreads(1)
    with Pool(6) as pool: res = [r for rr in pool.map(one, sorted(os.listdir(E))) for r in rr]
    idx = open(W + "sa_index.txt", "w"); tiles = []
    for i, (p, k, box, npx, t) in enumerate(res):
        idx.write(f"{i} {p} {k} {box} {npx}\n")
        s = 60 / t.shape[0]; t = cv2.resize(t, None, fx=min(s, 900 / t.shape[1]), fy=min(s, 900 / t.shape[1]))
        t = cv2.copyMakeBorder(t, 0, 60 - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, str(i), (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1); tiles.append(t)
    for j in range(0, len(tiles), 24):
        rows = []; cur = []; cw = 0
        for t in tiles[j:j + 24]:
            if cw + t.shape[1] + 6 > 1400 and cur: rows.append(cur); cur = []; cw = 0
            cur.append(t); cw += t.shape[1] + 6
        rows.append(cur)
        img = np.vstack([cv2.copyMakeBorder(np.hstack([np.hstack([t, np.full((60, 6, 3), 200, np.uint8)]) for t in r]), 0, 6, 0, 1400 - sum(t.shape[1] + 6 for t in r), cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows])
        cv2.imwrite(W + f"sa_montage_{j // 24}.jpg", img)
    print(len(res), "crops", sum(r[3] for r in res), "px")
