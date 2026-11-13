"""Crops a photographed page to the sheet's own edges — reference for ios/Runner/PageCrop.hpp and
android/.../imageprocessing/PageCropper.kt (keep the three in step).

A picture from the photo library is usually the sheet on a desk or in a hand: background around
it, the sheet's outline a perspective quad. Squared by a homography, that quad is the page. A
picture that already is just the page (scanner output, a CamScanner export) is returned unchanged,
and so is one where no quad can be trusted: a crop must never cut printed content away.

1. Paper mask, at a working size. Paper is colourless and bright; the phone's shadow darkens it
   but leaves it colourless, while wood, hands and most desks are coloured, and the rest (a dark
   desk, the room behind) is far darker. Both references are measured on the sheet itself — the
   middle of the picture — so a warm-white or grey page works too. Smoothed first so text and pen
   ink do not punch holes in it; the component under the centre, holes filled.
2. Candidate sides: long straight edges of the picture (Canny + Hough on the smoothed image, plus
   the mask's own outline: a grey desk has an edge but no colour, a coloured desk the reverse),
   merged into lines; the four frame borders too, for a sheet that runs out of the frame.
3. Every top / bottom / left / right combination of the strongest lines is a candidate quad,
   scored by how well it matches the paper mask (IoU) times how much of its sides real edges
   support. The mask alone is not enough: another sheet touching this one, or a grey desk, joins
   it; a straight edge alone is not either: a table rule is one too.
4. Sanity: convex, near-right angles once squared, a fair share of the frame, matching the mask
   well. A quad that is (almost) the whole frame means there is no background to remove.
5. Warp at full resolution; the output side lengths are the quad's longer opposite sides.

All sizes are relative to the working image, never fixed pixel counts.

usage: python page_crop.py <outdir> <image>...   → <outdir>/<name>_crop.png, <name>_viz.png
"""
import itertools
import os
import sys

import cv2
import numpy as np

WORK = 1000             # analysis size (long side)
MIN_AREA = 0.20         # the sheet holds at least this share of the frame
FULL_AREA = 0.99        # ...and a quad covering this much of it is the frame itself
MIN_IOU = 0.85          # the chosen quad matches the paper mask at least this well
MAX_ANGLE_DEV = 30.0    # interior angles within 90 +- this
LINES_PER_SIDE = 7      # strongest candidate lines kept per orientation


def smooth_size(h, w):
    # text and pen strokes are thin next to the sheet: a median a few text lines wide removes them
    return max(3, (min(h, w) // 50) | 1)


def paper_mask(blur):
    h, w = blur.shape[:2]
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[..., 0]
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    # the sheet's own colour and lightness: the middle of the picture
    cy0, cy1, cx0, cx1 = int(0.3 * h), int(0.7 * h), int(0.3 * w), int(0.7 * w)
    cc, cl = chroma[cy0:cy1, cx0:cx1], L[cy0:cy1, cx0:cx1]
    c_med = float(np.median(cc))
    c_spread = float(np.percentile(cc, 90) - c_med)
    l_dark = float(np.percentile(cl, 5))    # the darkest of the sheet: its shadows
    background = (chroma > c_med + max(3.0 * c_spread, 6.0)) | (L < 0.6 * l_dark)
    paper = (~background).astype(np.uint8) * 255
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(paper, 8)
    if n <= 1:
        return None
    c = lab_cc[h // 2, w // 2]
    if c == 0:
        c = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sheet = (lab_cc == c).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(sheet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(sheet)
    cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return filled


class Line:
    def __init__(self, p, d, support, frame=False):
        self.p = np.asarray(p, np.float64)
        d = np.asarray(d, np.float64)
        self.d = d / np.linalg.norm(d)
        self.support = support
        self.frame = frame


def intersect(a, b):
    det = a.d[0] * -b.d[1] + b.d[0] * a.d[1]
    if abs(det) < 1e-9:
        return None
    r = b.p - a.p
    t = (r[0] * -b.d[1] + b.d[0] * r[1]) / det
    return a.p + t * a.d


def edge_map(blur, mask):
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    mag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    hi = float(np.percentile(mag, 97))
    edges = cv2.Canny(gray, 0.5 * hi, hi, L2gradient=True) if hi > 0 else np.zeros_like(gray)
    outline = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return edges | outline


def candidate_lines(edges):
    h, w = edges.shape
    m = min(h, w)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=int(0.06 * m),
                           minLineLength=0.12 * m, maxLineGap=0.02 * m)
    if segs is None:
        segs = np.zeros((0, 1, 4))
    # merge collinear segments: same direction (within 3 degrees) and offset (within 1 % of the size)
    merged = []   # [theta, rho, length, points]
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(np.float64):
        d = np.array([x2 - x1, y2 - y1]); L = np.linalg.norm(d)
        th = np.arctan2(d[1], d[0]) % np.pi
        nrm = np.array([-np.sin(th), np.cos(th)])
        rho = nrm @ np.array([x1, y1])
        for g in merged:
            dth = abs(th - g[0]); dth = min(dth, np.pi - dth)
            if dth < np.radians(3):
                rho_g = rho if abs(th - g[0]) < np.pi / 2 else -rho
                if abs(rho_g - g[1]) < 0.01 * m:
                    g[2] += L; g[3] += [(x1, y1), (x2, y2)]
                    break
        else:
            merged.append([th, rho, L, [(x1, y1), (x2, y2)]])
    hz, vt = [], []
    for th, rho, L, pts in merged:
        pts = np.array(pts, np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        line = Line((x0, y0), (vx, vy), L)
        (hz if abs(vx) >= abs(vy) else vt).append(line)
    hz = sorted(hz, key=lambda l: -l.support)[:LINES_PER_SIDE]
    vt = sorted(vt, key=lambda l: -l.support)[:LINES_PER_SIDE]
    hz += [Line((0, 0), (1, 0), 0, True), Line((0, h - 1), (1, 0), 0, True)]
    vt += [Line((0, 0), (0, 1), 0, True), Line((w - 1, 0), (0, 1), 0, True)]
    return hz, vt


def side_support(a, b, near_edges, frame):
    if frame:
        return 1.0
    n = max(8, int(np.linalg.norm(b - a) / 4))
    t = np.linspace(0.05, 0.95, n)[:, None]
    pts = np.round(a + (b - a) * t).astype(int)
    h, w = near_edges.shape
    ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    if not ok.any():
        return 0.0
    pts = pts[ok]
    return float(np.mean(near_edges[pts[:, 1], pts[:, 0]] > 0)) * ok.mean()


def angles_ok(q):
    for i in range(4):
        a, b, c = q[(i + 3) % 4], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        ang = np.degrees(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)))
        if abs(ang - 90) > MAX_ANGLE_DEV:
            return False
    return True


def best_quad(mask, edges):
    h, w = mask.shape
    m = min(h, w)
    hz, vt = candidate_lines(edges)
    near = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=max(1, int(0.006 * m)))
    # IoU on a quarter-size mask (enough to rank candidates)
    f = 0.25
    ms = cv2.resize(mask, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST) > 0
    ms_area = ms.sum()
    tol = 0.02 * m
    best = None
    for top, bot in itertools.permutations(hz, 2):
        yt = intersect(top, Line((w / 2, 0), (0, 1), 0))
        yb = intersect(bot, Line((w / 2, 0), (0, 1), 0))
        if yt is None or yb is None or yb[1] - yt[1] < 0.3 * h:
            continue
        for lft, rgt in itertools.permutations(vt, 2):
            xl = intersect(lft, Line((0, h / 2), (1, 0), 0))
            xr = intersect(rgt, Line((0, h / 2), (1, 0), 0))
            if xl is None or xr is None or xr[0] - xl[0] < 0.3 * w:
                continue
            corners = [intersect(top, lft), intersect(top, rgt), intersect(bot, rgt), intersect(bot, lft)]
            if any(c is None for c in corners):
                continue
            q = np.array(corners)
            if (q[:, 0] < -tol).any() or (q[:, 0] > w - 1 + tol).any() or (q[:, 1] < -tol).any() or (q[:, 1] > h - 1 + tol).any():
                continue
            if not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)) or not angles_ok(q):
                continue
            qm = np.zeros(ms.shape, np.uint8)
            cv2.fillPoly(qm, [np.round(q * f).astype(np.int32)], 1)
            qm = qm > 0
            inter = (qm & ms).sum()
            iou = inter / max(1, (qm | ms).sum())
            sides = [(top, q[0], q[1]), (rgt, q[1], q[2]), (bot, q[2], q[3]), (lft, q[3], q[0])]
            sup = np.mean([side_support(a, b, near, line.frame) for line, a, b in sides])
            score = iou * (0.5 + 0.5 * sup)
            if best is None or score > best[0]:
                best = (score, q, iou, sup)
    return best


def crop_to_page(img):
    """(cropped image, how, quad in image coordinates or None): how = 'crop', or why the image is
    returned unchanged."""
    H, W = img.shape[:2]
    s = WORK / max(H, W)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    blur = cv2.medianBlur(small, smooth_size(*small.shape[:2]))
    mask = paper_mask(blur)
    if mask is None:
        return img, 'nomask', None
    best = best_quad(mask, edge_map(blur, mask))
    if best is None:
        return img, 'noquad', None
    _, q, iou, sup = best
    h, w = mask.shape
    area = cv2.contourArea(q.astype(np.float32))
    how = 'crop'
    if iou < MIN_IOU:
        how = 'iou%.2f' % iou
    elif area < MIN_AREA * w * h:
        how = 'small'
    elif area > FULL_AREA * w * h:
        how = 'full'
    if how != 'crop':
        return img, how, q / s
    # one working pixel inward, so no sliver of the background stays along the edges
    c = q.mean(0)
    q = q + (c - q) / np.linalg.norm(c - q, axis=1, keepdims=True)
    qf = (q / s).astype(np.float32)
    ow = int(round(max(np.linalg.norm(qf[1] - qf[0]), np.linalg.norm(qf[2] - qf[3]))))
    oh = int(round(max(np.linalg.norm(qf[3] - qf[0]), np.linalg.norm(qf[2] - qf[1]))))
    dst = np.array([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], np.float32)
    M = cv2.getPerspectiveTransform(qf, dst)
    out = cv2.warpPerspective(img, M, (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, how, qf


def main():
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    for path in sys.argv[2:]:
        img = cv2.imread(path)
        out, how, q = crop_to_page(img)
        name = os.path.splitext(os.path.basename(path))[0]
        viz = img.copy()
        if q is not None:
            cv2.polylines(viz, [q.astype(np.int32)], True, (0, 0, 255) if how == 'crop' else (0, 200, 255),
                          max(2, max(img.shape[:2]) // 300))
        cv2.imwrite(os.path.join(outdir, name + '_viz.png'), viz)
        cv2.imwrite(os.path.join(outdir, name + '_crop.png'), out)
        print(f'{name}: {how} {img.shape[1]}x{img.shape[0]} -> {out.shape[1]}x{out.shape[0]}')


if __name__ == '__main__':
    main()
