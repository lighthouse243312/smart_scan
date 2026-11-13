// Crops a photographed page to the sheet's own edges — a port of ml/prototype/page_crop.py (keep
// the two in step; Android: PageCropper.kt).
//
// A picture from the photo library is usually the sheet on a desk or in a hand: background around
// it, the sheet's outline a perspective quad. Squared by a homography, that quad is the page. A
// picture that already is just the page (scanner output, a CamScanner export) is returned
// unchanged, and so is one where no quad can be trusted: a crop must never cut printed content.
//
// 1. Paper mask, at a working size. Paper is colourless and bright; the phone's shadow darkens it
//    but leaves it colourless, while wood, hands and most desks are coloured, and the rest (a dark
//    desk, the room behind) is far darker. Both references are measured on the sheet itself — the
//    middle of the picture. Smoothed first so text and pen ink do not punch holes in it; the
//    component under the centre, holes filled.
// 2. Candidate sides: long straight edges (Canny + Hough on the smoothed image, plus the mask's own
//    outline: a grey desk has an edge but no colour, a coloured desk the reverse), merged into
//    lines; the four frame borders too, for a sheet that runs out of the frame.
// 3. Every top / bottom / left / right combination of the strongest lines is a candidate quad,
//    scored by its match with the paper mask (IoU) times how much of its sides real edges support.
//    The mask alone is not enough (another sheet touching this one, or a grey desk, joins it), nor
//    is a straight edge alone (a table rule is one too).
// 4. Sanity: convex, near-right angles once squared, a fair share of the frame, matching the mask
//    well. A quad that is (almost) the whole frame means there is no background to remove.
// 5. Warp at full resolution; the output side lengths are the quad's longer opposite sides.
//
// All sizes are relative to the working image, never fixed pixel counts.
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace pagecrop {

constexpr int kWork = 1000;            // analysis size (long side)
constexpr double kMinArea = 0.20;      // the sheet holds at least this share of the frame
constexpr double kFullArea = 0.99;     // ...and a quad covering this much of it is the frame itself
constexpr double kMinIou = 0.85;       // the chosen quad matches the paper mask at least this well
constexpr double kMaxAngleDev = 30.0;  // interior angles within 90 +- this
constexpr int kLinesPerSide = 7;       // strongest candidate lines kept per orientation

struct Line {
    cv::Point2d p, d;
    double support = 0;
    bool frame = false;
};

inline Line MakeLine(cv::Point2d p, cv::Point2d d, double support, bool frame = false) {
    double n = std::hypot(d.x, d.y);
    return {p, {d.x / n, d.y / n}, support, frame};
}

inline bool Intersect(const Line &a, const Line &b, cv::Point2d *out) {
    double det = a.d.x * -b.d.y + b.d.x * a.d.y;
    if (std::abs(det) < 1e-9) return false;
    cv::Point2d r = b.p - a.p;
    double t = (r.x * -b.d.y + b.d.x * r.y) / det;
    *out = a.p + t * a.d;
    return true;
}

inline float PercentileOf(std::vector<float> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    double idx = q / 100.0 * (v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = std::min(lo + 1, v.size() - 1);
    return (float)(v[lo] + (v[hi] - v[lo]) * (idx - lo));
}

inline int SmoothSize(int h, int w) { return std::max(3, (std::min(h, w) / 50) | 1); }

/// The sheet (255) at the working size; empty when there is none.
inline cv::Mat PaperMask(const cv::Mat &blur) {
    const int h = blur.rows, w = blur.cols;
    cv::Mat lab;
    cv::cvtColor(blur, lab, cv::COLOR_BGR2Lab);
    lab.convertTo(lab, CV_32FC3);
    std::vector<cv::Mat> ch;
    cv::split(lab, ch);
    cv::Mat a = ch[1] - 128, b = ch[2] - 128, chroma;
    cv::magnitude(a, b, chroma);
    const cv::Mat &L = ch[0];
    // the sheet's own colour and lightness: the middle of the picture
    cv::Rect centre((int)(0.3 * w), (int)(0.3 * h), (int)(0.7 * w) - (int)(0.3 * w), (int)(0.7 * h) - (int)(0.3 * h));
    std::vector<float> cc, cl;
    for (int y = centre.y; y < centre.y + centre.height; y++) {
        const float *c = chroma.ptr<float>(y), *l = L.ptr<float>(y);
        for (int x = centre.x; x < centre.x + centre.width; x++) { cc.push_back(c[x]); cl.push_back(l[x]); }
    }
    const float cMed = PercentileOf(cc, 50), cSpread = PercentileOf(cc, 90) - cMed;
    const float lDark = PercentileOf(cl, 5);   // the darkest of the sheet: its shadows
    cv::Mat background = (chroma > cMed + std::max(3.0f * cSpread, 6.0f)) | (L < 0.6f * lDark);
    cv::Mat paper = ~background;
    cv::Mat labels, stats, cents;
    int n = cv::connectedComponentsWithStats(paper, labels, stats, cents, 8, CV_32S);
    if (n <= 1) return {};
    int c = labels.at<int>(h / 2, w / 2);
    if (c == 0) {
        int best = 0;
        for (int i = 1; i < n; i++) if (stats.at<int>(i, cv::CC_STAT_AREA) > best) { best = stats.at<int>(i, cv::CC_STAT_AREA); c = i; }
    }
    cv::Mat sheet = labels == c;
    std::vector<std::vector<cv::Point>> cnts;
    cv::findContours(sheet, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (cnts.empty()) return {};
    size_t big = 0;
    for (size_t i = 1; i < cnts.size(); i++) if (cv::contourArea(cnts[i]) > cv::contourArea(cnts[big])) big = i;
    cv::Mat filled = cv::Mat::zeros(sheet.size(), CV_8U);
    cv::drawContours(filled, cnts, (int)big, cv::Scalar(255), cv::FILLED);
    return filled;
}

inline cv::Mat EdgeMap(const cv::Mat &blur, const cv::Mat &mask) {
    cv::Mat gray, gx, gy, mag;
    cv::cvtColor(blur, gray, cv::COLOR_BGR2GRAY);
    cv::Sobel(gray, gx, CV_32F, 1, 0);
    cv::Sobel(gray, gy, CV_32F, 0, 1);
    cv::magnitude(gx, gy, mag);
    std::vector<float> v(mag.begin<float>(), mag.end<float>());
    const float hi = PercentileOf(v, 97);
    cv::Mat edges = cv::Mat::zeros(gray.size(), CV_8U);
    if (hi > 0) cv::Canny(gray, edges, 0.5 * hi, hi, 3, true);
    cv::Mat outline;
    cv::morphologyEx(mask, outline, cv::MORPH_GRADIENT, cv::Mat::ones(3, 3, CV_8U));
    return edges | outline;
}

inline void CandidateLines(const cv::Mat &edges, std::vector<Line> *hz, std::vector<Line> *vt) {
    const int h = edges.rows, w = edges.cols, m = std::min(h, w);
    std::vector<cv::Vec4i> segs;
    cv::HoughLinesP(edges, segs, 1, CV_PI / 360, (int)(0.06 * m), 0.12 * m, 0.02 * m);
    // merge collinear segments: same direction (within 3 degrees) and offset (within 1 % of the size)
    struct Group { double th, rho, length; std::vector<cv::Point2f> pts; };
    std::vector<Group> merged;
    for (const cv::Vec4i &s : segs) {
        const double x1 = s[0], y1 = s[1], x2 = s[2], y2 = s[3];
        const double len = std::hypot(x2 - x1, y2 - y1);
        double th = std::fmod(std::atan2(y2 - y1, x2 - x1) + CV_PI, CV_PI);
        const double rho = -std::sin(th) * x1 + std::cos(th) * y1;
        bool joined = false;
        for (Group &g : merged) {
            double dth = std::abs(th - g.th);
            dth = std::min(dth, CV_PI - dth);
            if (dth >= 3 * CV_PI / 180) continue;
            const double rhoG = std::abs(th - g.th) < CV_PI / 2 ? rho : -rho;
            if (std::abs(rhoG - g.rho) >= 0.01 * m) continue;
            g.length += len;
            g.pts.emplace_back((float)x1, (float)y1);
            g.pts.emplace_back((float)x2, (float)y2);
            joined = true;
            break;
        }
        if (!joined) merged.push_back({th, rho, len, {cv::Point2f((float)x1, (float)y1), cv::Point2f((float)x2, (float)y2)}});
    }
    for (const Group &g : merged) {
        cv::Vec4f l;
        cv::fitLine(g.pts, l, cv::DIST_L2, 0, 0.01, 0.01);
        Line line = MakeLine({l[2], l[3]}, {l[0], l[1]}, g.length);
        (std::abs(l[0]) >= std::abs(l[1]) ? hz : vt)->push_back(line);
    }
    auto keepStrongest = [](std::vector<Line> *v) {
        std::stable_sort(v->begin(), v->end(), [](const Line &a, const Line &b) { return a.support > b.support; });
        if ((int)v->size() > kLinesPerSide) v->resize(kLinesPerSide);
    };
    keepStrongest(hz);
    keepStrongest(vt);
    hz->push_back(MakeLine({0, 0}, {1, 0}, 0, true));
    hz->push_back(MakeLine({0, (double)h - 1}, {1, 0}, 0, true));
    vt->push_back(MakeLine({0, 0}, {0, 1}, 0, true));
    vt->push_back(MakeLine({(double)w - 1, 0}, {0, 1}, 0, true));
}

inline double SideSupport(cv::Point2d a, cv::Point2d b, const cv::Mat &nearEdges, bool frame) {
    if (frame) return 1.0;
    const int n = std::max(8, (int)(cv::norm(b - a) / 4));
    int inside = 0, hit = 0;
    for (int i = 0; i < n; i++) {
        const double t = 0.05 + 0.9 * i / (n - 1);
        const int x = (int)std::lround(a.x + (b.x - a.x) * t), y = (int)std::lround(a.y + (b.y - a.y) * t);
        if (x < 0 || y < 0 || x >= nearEdges.cols || y >= nearEdges.rows) continue;
        inside++;
        if (nearEdges.at<uchar>(y, x)) hit++;
    }
    return inside ? (double)hit / inside * ((double)inside / n) : 0.0;
}

inline bool AnglesOk(const std::vector<cv::Point2d> &q) {
    for (int i = 0; i < 4; i++) {
        cv::Point2d v1 = q[(i + 3) % 4] - q[i], v2 = q[(i + 1) % 4] - q[i];
        double c = v1.dot(v2) / (cv::norm(v1) * cv::norm(v2));
        double ang = std::acos(std::max(-1.0, std::min(1.0, c))) * 180 / CV_PI;
        if (std::abs(ang - 90) > kMaxAngleDev) return false;
    }
    return true;
}

struct Fit { double score = -1, iou = 0; std::vector<cv::Point2d> quad; };

inline Fit BestQuad(const cv::Mat &mask, const cv::Mat &edges) {
    const int h = mask.rows, w = mask.cols, m = std::min(h, w);
    std::vector<Line> hz, vt;
    CandidateLines(edges, &hz, &vt);
    cv::Mat nearEdges;
    cv::dilate(edges, nearEdges, cv::Mat::ones(3, 3, CV_8U), cv::Point(-1, -1), std::max(1, (int)(0.006 * m)));
    // IoU on a quarter-size mask (enough to rank candidates)
    const double f = 0.25;
    cv::Mat ms;
    cv::resize(mask, ms, cv::Size(), f, f, cv::INTER_NEAREST);
    ms = ms > 0;
    const double tol = 0.02 * m;
    const Line midV = MakeLine({w / 2.0, 0}, {0, 1}, 0), midH = MakeLine({0, h / 2.0}, {1, 0}, 0);
    Fit best;
    cv::Mat qm(ms.size(), CV_8U);
    for (size_t ti = 0; ti < hz.size(); ti++)
        for (size_t bi = 0; bi < hz.size(); bi++) {
            if (ti == bi) continue;
            const Line &top = hz[ti], &bot = hz[bi];
            cv::Point2d yt, yb;
            if (!Intersect(top, midV, &yt) || !Intersect(bot, midV, &yb) || yb.y - yt.y < 0.3 * h) continue;
            for (size_t li = 0; li < vt.size(); li++)
                for (size_t ri = 0; ri < vt.size(); ri++) {
                    if (li == ri) continue;
                    const Line &lft = vt[li], &rgt = vt[ri];
                    cv::Point2d xl, xr;
                    if (!Intersect(lft, midH, &xl) || !Intersect(rgt, midH, &xr) || xr.x - xl.x < 0.3 * w) continue;
                    std::vector<cv::Point2d> q(4);
                    if (!Intersect(top, lft, &q[0]) || !Intersect(top, rgt, &q[1]) || !Intersect(bot, rgt, &q[2]) || !Intersect(bot, lft, &q[3])) continue;
                    bool outside = false;
                    for (const cv::Point2d &p : q)
                        if (p.x < -tol || p.x > w - 1 + tol || p.y < -tol || p.y > h - 1 + tol) outside = true;
                    if (outside) continue;
                    std::vector<cv::Point2f> qf(q.begin(), q.end());
                    if (!cv::isContourConvex(qf) || !AnglesOk(q)) continue;
                    qm.setTo(0);
                    std::vector<cv::Point> qs;
                    for (const cv::Point2d &p : q) qs.emplace_back((int)std::lround(p.x * f), (int)std::lround(p.y * f));
                    cv::fillPoly(qm, std::vector<std::vector<cv::Point>>{qs}, cv::Scalar(255));
                    const int inter = cv::countNonZero(qm & ms), uni = cv::countNonZero(qm | ms);
                    const double iou = (double)inter / std::max(1, uni);
                    const Line *sides[4] = {&top, &rgt, &bot, &lft};
                    double sup = 0;
                    for (int s = 0; s < 4; s++) sup += SideSupport(q[s], q[(s + 1) % 4], nearEdges, sides[s]->frame);
                    sup /= 4;
                    const double score = iou * (0.5 + 0.5 * sup);
                    if (score > best.score) best = {score, iou, q};
                }
        }
    return best;
}

/// The page cut out of `img`; `how` = "crop", or why `img` is returned unchanged ("full": no
/// background to remove, "iou"/"small"/"noquad"/"nomask": no quad to trust).
inline cv::Mat CropToPage(const cv::Mat &img, std::string *how) {
    const double s = (double)kWork / std::max(img.cols, img.rows);
    cv::Mat small, blur;
    cv::resize(img, small, cv::Size(), s, s, cv::INTER_AREA);
    cv::medianBlur(small, blur, SmoothSize(small.rows, small.cols));
    cv::Mat mask = PaperMask(blur);
    if (mask.empty()) { *how = "nomask"; return img.clone(); }
    Fit fit = BestQuad(mask, EdgeMap(blur, mask));
    if (fit.quad.empty()) { *how = "noquad"; return img.clone(); }
    std::vector<cv::Point2f> q(fit.quad.begin(), fit.quad.end());
    const double area = cv::contourArea(q), frameArea = (double)mask.cols * mask.rows;
    if (fit.iou < kMinIou) { *how = "iou"; return img.clone(); }
    if (area < kMinArea * frameArea) { *how = "small"; return img.clone(); }
    if (area > kFullArea * frameArea) { *how = "full"; return img.clone(); }
    // one working pixel inward, so no sliver of the background stays along the edges
    cv::Point2f c = (q[0] + q[1] + q[2] + q[3]) * 0.25f;
    for (cv::Point2f &p : q) {
        cv::Point2f d = c - p;
        p += d * (float)(1.0 / cv::norm(d));
        p *= (float)(1.0 / s);
    }
    const int ow = (int)std::lround(std::max(cv::norm(q[1] - q[0]), cv::norm(q[2] - q[3])));
    const int oh = (int)std::lround(std::max(cv::norm(q[3] - q[0]), cv::norm(q[2] - q[1])));
    std::vector<cv::Point2f> dst = {{0, 0}, {(float)ow - 1, 0}, {(float)ow - 1, (float)oh - 1}, {0, (float)oh - 1}};
    cv::Mat M = cv::getPerspectiveTransform(q, dst), out;
    cv::warpPerspective(img, out, M, cv::Size(ow, oh), cv::INTER_CUBIC, cv::BORDER_REPLICATE);
    *how = "crop";
    return out;
}

}  // namespace pagecrop
