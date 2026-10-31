# mk1600.py <tag> <page>: the page and its print mask at the app's working size -> work/w16/<page>_img/_pm.png
import sys, os, numpy as np, cv2
tag, p = sys.argv[1], sys.argv[2]; os.makedirs("work/w16", exist_ok=True)
full = cv2.imread("/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3/" + p + ".png"); H, W = full.shape[:2]
s = 1600 / max(H, W); w, h = round(W * s), round(H * s)
cv2.imwrite("work/w16/%s_img.png" % p, cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA))
m = cv2.resize(cv2.imread("work/scratchpad/eval3/" + tag + "/" + p + ".png", -1), (w, h), interpolation=cv2.INTER_NEAREST) > 0
cv2.imwrite("work/w16/%s_pm.png" % p, (((m[..., 0] | m[..., 1]) & ~m[..., 3]) * 255).astype(np.uint8))
