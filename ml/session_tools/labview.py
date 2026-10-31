# labview.py <tag> <page> x0 y0 x1 y1: three stacked panels at 2x: image | labels (hw red, print blue, both magenta) | mask A
import sys, os, numpy as np, cv2
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work/scratchpad/eval3/")
t, p = sys.argv[1], sys.argv[2]; x0, y0, x1, y1 = map(int, sys.argv[3:7]); d = np.load(L + p + ".npz"); img = d["image"][..., ::-1]; h, w = img.shape[:2]
m = cv2.resize(cv2.imread(E + t + "/" + p + ".png", -1)[..., 3], (w, h), interpolation=cv2.INTER_NEAREST) > 0
yp, yh = (d["y"] & 1) > 0, (d["y"] & 2) > 0
lab = np.full_like(img, 255); lab[yp] = (255, 0, 0); lab[yh] = (0, 0, 255); lab[yp & yh] = (255, 0, 255)
ma = np.full_like(img, 255); ma[d["ink"] > 0] = (200, 200, 200); ma[m] = (0, 0, 200)
s = lambda a: cv2.resize(a[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
cv2.imwrite("work/lv.png", np.vstack([s(img), s(lab), s(ma)]))
