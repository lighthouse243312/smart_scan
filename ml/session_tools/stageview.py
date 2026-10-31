# stageview.py <page> x0 y0 x1 y1 (label 1536 coords): original | color_hw | model_hw | s1 | s2 | s3 | final A, stacked
import sys, numpy as np, cv2
p = sys.argv[1]; b = list(map(int, sys.argv[2:6])); d = "work/st/" + p + "_st_"
o = cv2.imread("../real/batch3/" + p + ".png"); k = o.shape[0] / 1536.0
def crop(a):
    s = a.shape[0] / 1536.0; c = a[int(b[1] * s):int(b[3] * s), int(b[0] * s):int(b[2] * s)]
    c = cv2.resize(c, (int((b[2] - b[0]) * 3), int((b[3] - b[1]) * 3)), interpolation=cv2.INTER_NEAREST)
    return c if c.ndim == 3 else cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
rows = [crop(o)]
for f in ["color_hw", "model_hw", "s1_colour", "s2_vote", "s3_finish"]:
    rows += [crop(cv2.imread(d + f + ".png", -1)), np.full((3, rows[0].shape[1], 3), (0, 160, 0), np.uint8)]
rows.append(crop(cv2.imread(d + "mask.png", -1)[..., 3]))
cv2.imwrite("work/stv.png", np.vstack(rows))
