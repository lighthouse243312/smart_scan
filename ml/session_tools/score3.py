"""Score eval3/<tag> masks against batch3 labels_fixed (finetune_v7.RealAcc), per page and total;
also split handwriting recall into coloured vs neutral (black / pencil) ink."""
import sys, os, numpy as np, cv2
sys.path.insert(0, "/Users/dangnguyen/Downloads/Projects/smart scan/ml")
from finetune_v7 import RealAcc
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/session_tools/work/scratchpad/eval3/"
tags = sys.argv[1:]; pages = sorted(f[:-4] for f in os.listdir(E + tags[0]))
tot = {t: RealAcc() for t in tags}; col = {t: np.zeros(4) for t in tags}
print("page    " + " | ".join(f"{t:^21s}" for t in tags))
for p in pages:
    d = np.load(L + p + ".npz"); pg = {"y": np.stack([(d["y"] & 1) > 0, (d["y"] & 2) > 0], -1).astype(np.float32),
        "valid": np.stack([(d["valid"] & 1) > 0, (d["valid"] & 2) > 0], -1).astype(np.float32), "ink": d["ink"] > 0}
    img = d["image"]; h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab).astype(np.float32); C = cv2.blur(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), (3, 3))
    yh = (pg["y"][..., 1] > 0.5) & (pg["valid"][..., 1] > 0.5)
    row = []
    for t in tags:
        m = cv2.imread(E + t + "/" + p + ".png", cv2.IMREAD_UNCHANGED)
        if m is None: row.append("   -"); continue
        hw = (cv2.resize(m[..., 3], (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
        a = RealAcc(); x = np.stack([np.ones_like(hw), hw], -1); a.add(x, pg); tot[t].add(x, pg); r = a.result()
        cc = yh & (C >= 8); nn = yh & (C < 8)
        col[t] += [(hw[cc] > 0).sum(), cc.sum(), (hw[nn] > 0).sum(), nn.sum()]
        row.append(f"{r['hw_recall']*100:6.2f} {r['hw_precision']*100:6.2f} {r['print_kept']*100:7.3f}")
    print(f"{p:7s} " + " | ".join(row))
print("TOTAL   " + " | ".join(f"{tot[t].result()['hw_recall']*100:6.2f} {tot[t].result()['hw_precision']*100:6.2f} {tot[t].result()['print_kept']*100:7.3f}" for t in tags))
for t in tags: print(f"{t}: colour-ink hw recall {100*col[t][0]/col[t][1]:.2f}%   neutral (black/pencil) hw recall {100*col[t][2]/col[t][3]:.2f}%")
