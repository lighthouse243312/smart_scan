# sxwhy.py <img> <printmask> <out.png> [y0 y1]: sx.explain with every candidate line's fate (the sx.py
# line that rejected it, or OK) drawn on the page and printed.
import os, sys, re, numpy as np, cv2
src = open(os.environ.get("SX", "sx.py")).read().split("\n")
st = next(i for i, l in enumerate(src) if l.startswith("    for s in range(1, nS):"))
for i in range(st, len(src)):
    l = src[i]; ind = len(l) - len(l.lstrip())
    if "continue" in l and (ind == 8 or "if np.abs(r0)" in l or "(tot and run" in l or "if not (own_ok" in l or "nbr(y0" in l or "shown & free2" in l or (ind == 12 and ("if_.sum()" in l or "len(allfeet)" in l))):
        src[i] = l.replace("continue", "WHY.append((s, x, y, w, h, %d)); continue" % (i + 1))
src.insert(src.index("    return (pen, prt, lines) if withLines else (pen, prt)"), "")
code = "\n".join(src).replace("lines[y0:y1, x0:x1] |= line.astype(np.uint8)", "lines[y0:y1, x0:x1] |= line.astype(np.uint8); WHY.append((s, x, y, w, h, 0))")
ns = {"WHY": []}; exec(compile(code, "sx.py", "exec"), ns)
img = cv2.imread(sys.argv[1]); pm = cv2.imread(sys.argv[2], 0)
kw = dict(a.split("=") for a in sys.argv[6:]); kw = {k: float(v) for k, v in kw.items()}
for k_ in ("FEET", "ALLMIN", "NB"):
    if k_ in kw: kw[k_] = int(kw[k_])
pen, cov = ns["explain"](img, printMask=(pm > 0).astype(np.uint8), DBG=True, **kw)
ya, yb = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, img.shape[0])
v = img.copy(); v[pen > 0] = (0, 0, 255)
for s, x, y, w, h, why in ns["WHY"]:
    if not (ya <= y < yb): continue
    print(s, x, y, w, h, why or "OK")
    cv2.rectangle(v, (x, y), (x + w - 1, y + h - 1), (0, 160, 0) if not why else (255, 0, 0), 1)
    cv2.putText(v, str(why or "OK"), (x, y - 1), cv2.FONT_HERSHEY_PLAIN, 0.7, (0, 120, 0) if not why else (200, 0, 0), 1)
print("hwx", [w_ for w_ in ns.get("WHYX", []) if ya <= w_[1] < yb])
cv2.imwrite(sys.argv[3], cv2.resize(v[ya:yb], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
