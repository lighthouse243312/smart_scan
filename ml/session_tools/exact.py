# Unrounded RealAcc totals and raw counts for the given eval3 tags
import sys, os, numpy as np, cv2
sys.path.insert(0, "/Users/dangnguyen/Downloads/Projects/smart scan/ml"); from finetune_v7 import RealAcc
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work/scratchpad/eval3/")
acc = {t: RealAcc() for t in sys.argv[1:]}
for f in sorted(os.listdir(E + sys.argv[1])):
    d = np.load(L + f[:-4] + ".npz"); h, w = d["image"].shape[:2]
    pg = {"y": np.stack([(d["y"] & 1) > 0, (d["y"] & 2) > 0], -1).astype(np.float32), "valid": np.stack([(d["valid"] & 1) > 0, (d["valid"] & 2) > 0], -1).astype(np.float32), "ink": d["ink"] > 0}
    for t in acc:
        hw = (cv2.resize(cv2.imread(E + t + "/" + f, -1)[..., 3], (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
        acc[t].add(np.stack([np.ones_like(hw), hw], -1), pg)
for t, a in acc.items():
    r = a.result(); c = a.c
    print("%-9s recall %.5f  prec %.5f  kept %.6f   hw_tp %d hw_fp %d print_erased %d" % (t, r["hw_recall"] * 100, r["hw_precision"] * 100, r["print_kept"] * 100, c["h_tp"], c["h_fp"], c["po_hw"]))
