# errview.py <tag> <page> [x0 y0 x1 y1]: colour map of errors on the label image.
# red = pure print erased, magenta = hw fp on unlabelled-ink, blue = missed hw, faint green = hw caught.
import sys, os, numpy as np, cv2
L = "/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/labels_fixed/"
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work/scratchpad/eval3/")
t, p = sys.argv[1], sys.argv[2]; d = np.load(L + p + ".npz"); img = d["image"].copy(); h, w = img.shape[:2]
m = cv2.resize(cv2.imread(E + t + "/" + p + ".png", -1)[..., 3], (w, h), interpolation=cv2.INTER_NEAREST) > 0
yp, yh = (d["y"] & 1) > 0, (d["y"] & 2) > 0; vp, vh = (d["valid"] & 1) > 0, (d["valid"] & 2) > 0; ink = d["ink"] > 0
o = (img * 0.55 + 110).astype(np.uint8) if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
o[m & yh] = (150, 230, 150); o[~m & yh & vh] = (255, 0, 0); o[m & ~yh & ~yp & ink & vh] = (255, 0, 255); o[m & yp & ~yh & vp] = (0, 0, 255)
if len(sys.argv) > 6: x0, y0, x1, y1 = map(int, sys.argv[3:7]); o = o[y0:y1, x0:x1]
cv2.imwrite("work/ev_%s.jpg" % p, o[..., ::-1] if False else o, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(o.shape)
