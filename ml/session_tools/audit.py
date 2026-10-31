"""Label audit for batch3: ink pieces whose label strongly disagrees with the model and the colour."""
import sys, os, json, glob, numpy as np, cv2, torch
ML = "/Users/dangnguyen/Downloads/Projects/smart scan/ml"; sys.path.insert(0, ML); os.chdir(ML)
import ink_seg_model as M
from infer_util import predict_page
O = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/session_tools/work/audit/"
net = M.make_torch_model().to("mps"); net.load_state_dict(torch.load(sys.argv[1], map_location="mps")); net.eval()
L = "real/batch3/labels/"
pages = sorted(os.path.basename(p)[:-4] for p in glob.glob(L + "*.npz"))
rows = []
for p in pages:
    d = np.load(L + p + ".npz"); img = d["image"]; y = d["y"]; v = d["valid"]
    yh = (y & 2) > 0; yp = (y & 1) > 0; vh = (v & 2) > 0; vp = (v & 1) > 0
    q = predict_page(net, img, "mps"); np.save(O + f"q_{p}.npy", q.astype(np.float16))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab).astype(np.float32); chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    # pieces = connected ink (labelled anything)
    ink = (yh | yp)
    n, l, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    area = st[:, 4].astype(float)
    def mean(a): return np.bincount(l.ravel(), a.ravel().astype(float), n) / np.maximum(area, 1)
    fh = mean(yh & vh); fp = mean(yp & ~yh & vp); mh = mean(q[..., 1]); mp = mean(q[..., 0]); mc = mean(chroma)
    hw_as_print = [i for i in range(1, n) if area[i] >= 25 and fh[i] > 0.7 and mh[i] < 0.25 and mp[i] > 0.5 and mc[i] < 12]
    print_as_hw = [i for i in range(1, n) if area[i] >= 25 and fp[i] > 0.7 and mh[i] > 0.6]
    a1 = int(sum(area[i] for i in hw_as_print)); a2 = int(sum(area[i] for i in print_as_hw))
    tot_hw = int((yh & vh).sum())
    rows.append((p, tot_hw, a1, a2, [tuple(int(t) for t in st[i, :4]) for i in hw_as_print], [tuple(int(t) for t in st[i, :4]) for i in print_as_hw]))
    print(f"{p}: hw {tot_hw:6d}  hw-label-but-model-print {a1:5d} ({len(hw_as_print)})  print-label-but-model-hw {a2:5d} ({len(print_as_hw)})", flush=True)
json.dump(rows, open(O + "audit.json", "w"))
