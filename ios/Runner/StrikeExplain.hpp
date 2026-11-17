// A black / pencil line struck through printed words: colour cannot tell the pen from the print, so the
// page's own printed font does. Straight runs of ink longer than a letter are the candidate lines; the
// page's repeated printed letters (the bank) are matched over each line's window, judged only off the
// pen, and the ink no letter explains is the pen. A line is taken for a strike only when:
//  - it is not a printed rule or frame edge (long level ink, or ink running on past its ends), not an
//    arc (a clock face), not in a picture or bold print, not coloured (the colour steps own that);
//  - it runs through the bodies of print letters standing on one baseline, above that baseline (an
//    underline runs below it);
//  - the pen shows along its length, and in open paper between or beyond the letters.
// Print beside an accepted line that a letter explains goes back to print; print the pen crosses stays
// under the pen (erased and redrawn from the overlap).
// Runs on the working page as it comes (long side 1600 px). Measured on the Android twin, 67 labelled
// pages: handwriting recall 97.631 -> 97.644, precision 94.144 -> 94.145, print kept 99.31320 -> 99.31324%.
// Mirrors StrikeExplain.kt on Android.
#pragma once

#import <opencv2/opencv.hpp>
#import "FastCorr.hpp"
#import <algorithm>
#import <atomic>
#import <cmath>
#import <deque>
#import <functional>
#import <mutex>
#import <vector>

namespace strikeexplain {

const double kMinLen = 1.6;   // shortest candidate line, in text heights (a strike over "is", "a")
const double kHwx = 0.7;      // a strike the steps before already hold this much of as pen: only its ends are taken
const double kStem = 0.3;     // past its ends a strike high in the letters may cross this much of a stem (text heights)
const double kExt = 1.0;      // how far past its straight run a strike's own ink is followed, in text heights
const double kGB = 0.5;       // open paper beside the pen: no other print within this many text heights of the line
const double kHook = 0.8;     // a strike's end flick: within this many text heights of the end...
const double kHookH = 0.6;    // ...and no taller than this
// on a printed line a strike was accepted on, another the writer drew at the same height (within this many
// text heights of it, over letters on the same baseline) is a strike too, though too short to show in open
// paper ("is", "a" struck through)
const double kPeer = 0.5;
// ...through the letters' body: no higher above the baseline than this many text heights (an "f"'s or "t"'s
// crossbar runs at the small letters' top, joined into a level run in "off", "tt")
const double kBody = 0.75;
// the strikes' line rules (above, and the ink hanging below a struck line) hold only on a line of text: print
// standing on its baseline this many text heights wide in all (struck words count, their letters run
// together), within kRow text heights of the strike
const double kRowWidth = 6.0;
const double kRow = 15.0;

struct Glyph { int w, h; cv::Mat t, r; double n; int last; std::vector<uchar> bits, ring; int ringN; bool closed; };
struct Hit { double sc, n; int x, y, g; double onpen, exact, offn; };

inline double Median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end()); const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

inline long RoundHalfUp(double v) { return (long)std::floor(v + 0.5); }

inline std::vector<float> Shape(const cv::Mat &m) {
    cv::Mat f, r; m.convertTo(f, CV_32F); cv::resize(f, r, cv::Size(16, 16), 0, 0, cv::INTER_AREA);
    std::vector<float> v(r.begin<float>(), r.end<float>());
    double s = 0; for (float x : v) s += x * x;
    const float nrm = (float)(std::sqrt(s) + 1e-6);
    for (float &x : v) x /= nrm;
    return v;
}

inline float Dot(const std::vector<float> &a, const std::vector<float> &b) { float s = 0; for (size_t i = 0; i < a.size(); i++) s += a[i] * b[i]; return s; }

// 2 x max distance to paper: the stroke's widest
inline double MaxWeight(const cv::Mat &m) {
    cv::Mat p, dt; cv::copyMakeBorder(m, p, 1, 1, 1, 1, cv::BORDER_CONSTANT, 0);
    cv::distanceTransform(p, dt, cv::DIST_L2, 3);
    double mx; cv::minMaxLoc(dt, nullptr, &mx); return 2 * mx;
}

// stroke width as 2 x area / perimeter: steady where a distance map only gives a few values
inline double AreaWidth(const cv::Mat &m) {
    cv::Mat p; cv::copyMakeBorder(m, p, 1, 1, 1, 1, cv::BORDER_CONSTANT, 0);
    const double area = cv::countNonZero(p);
    std::vector<std::vector<cv::Point>> cs; cv::findContours(p, cs, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
    double per = 0; for (auto &c : cs) per += cv::arcLength(c, true);
    return 2 * area / std::max(1.0, per);
}

inline std::vector<float> Match(const cv::Mat &img, const cv::Mat &t, int *cols) {
    cv::Mat r; fastcorr::CCorr(img, t, r); *cols = r.cols;
    return std::vector<float>(r.begin<float>(), r.end<float>());
}

struct Page {
    int W, H, th;
    const std::vector<uchar> *ink, *segB, *printMask;
    const std::vector<int> *ls;
    const std::vector<Glyph> *glyphs; const std::vector<double> *rSum; double wbank;
    std::vector<uchar> *pen, *prt, *lines, *und, *gap, *rest, *paint;
    // accepted strikes (height, baseline, window columns at the page's rows); null on the first pass
    const std::vector<cv::Vec4d> *near; std::vector<cv::Vec4d> *peers; std::mutex *mu;
    // lines that passed all but showing in open paper (first pass): height, baseline, window columns
    std::vector<cv::Vec4d> *shy;
};

// A line's ink followed out from its straight run: up to kExt text heights past each end while it runs on
// unbroken, and through the gaps inside it, a column at a time along the fitted line (1 px of drift a step, no further than a quarter
// text height off it), while the ink stays as thin as the run (a letter's stem stops it). Ink a letter
// explains is left out.
inline std::vector<uchar> Trace(const std::vector<float> &I, const std::vector<uchar> &own, const std::vector<uchar> &cover, int ww, int wh, int th, double stemMax) {
    std::vector<uchar> out(ww * wh, 0), has(ww, 0);
    double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) if (own[r * ww + c]) {
        n++; sx += c; sy += r; sxx += (double)c * c; sxy += (double)c * r; has[c] = 1;
    }
    const double den = n * sxx - sx * sx;
    if (n < 2 || den <= 0) return out;
    const double k = (n * sxy - sx * sy) / den, c0 = (sy - k * sx) / n;
    int nc = 0; for (int c = 0; c < ww; c++) nc += has[c];
    const int thick = std::max(1, (int)std::nearbyint(n / nc));
    const double drift = std::max(2.0, 0.25 * th);
    auto ink = [&](int r, int c) { return I[r * ww + c] > 0; };
    auto walk = [&](int from, int to, int step, int gaps) {
        int cy = -1, gap = 0, stem = 0;
        for (int cx = from; step > 0 ? cx < to : cx > to; cx += step) {
            if (cx < 0 || cx >= ww) return;
            if (has[cx]) { cy = -1; gap = 0; continue; }
            const double py = k * cx + c0; const int y0 = cy < 0 ? (int)std::nearbyint(py) : cy;
            int yy = -1;
            for (int o : {0, -1, 1}) { const int r = y0 + o; if (r >= 0 && r < wh && ink(r, cx)) { yy = r; break; } }
            if (yy < 0) { if (++gap > gaps) return; continue; }
            int a = yy, b = yy;
            while (a > 0 && ink(a - 1, cx)) a--;
            while (b < wh - 1 && ink(b + 1, cx)) b++;
            if (std::abs(yy - py) > drift) return;   // off the line
            if (b - a + 1 > thick + (gaps > 0 ? 2 : 0)) {
                // a letter's stem: past the ends, the pen may cross a letter the font explains to go on
                stem++;
                if (gaps > 0 || !cover[yy * ww + cx] || stem > stemMax * th) return;
                continue;
            }
            gap = 0; cy = yy; stem = 0;
            for (int r = a; r <= b; r++) if (!cover[r * ww + cx]) out[r * ww + cx] = 1;
        }
    };
    int xa = 0; while (!has[xa]) xa++;
    int xb = ww - 1; while (!has[xb]) xb--;
    const int reach = (int)(kExt * th);
    // past the ends the ink runs on unbroken and no thicker than the run (a gap or a thicker mark there is
    // the next mark: a printed dash)
    walk(xa - 1, xa - 1 - reach, -1, 0); walk(xb + 1, xb + 1 + reach, 1, 0);
    // gaps inside the run
    for (int xi = xa; xi <= xb;) {
        if (has[xi]) { xi++; continue; }
        int xj = xi; while (xj <= xb && !has[xj]) xj++;
        walk(xi, xj, 1, 2); xi = xj;
    }
    return out;
}

// One candidate line in its window: the letters it crosses, and the pen they leave unexplained.
// The flick a pen makes where it lands or lifts, at either end of a strike: ink joined to the pen's last
// columns that no letter explains, within kHook text heights of that end, and small (no taller than kHookH
// text heights: a slash or a letter the bank lacks runs on, and then none is taken).
inline void Hooks(std::vector<uchar> &p, cv::Mat &lb, const std::vector<float> &I, const std::vector<uchar> &cover, int ww, int wh, int th) {
    int xa = ww, xb = -1;
    for (size_t j = 0; j < p.size(); j++) if (p[j]) { const int c = (int)j % ww; xa = std::min(xa, c); xb = std::max(xb, c); }
    if (xb < 0) return;
    const double reach = kHook * th;
    for (int xe : {xa, xb}) {
        std::vector<uchar> seen(p.size(), 0); std::vector<int> q, got;
        int ra = wh, rb = -1;
        for (size_t j = 0; j < p.size(); j++) if (p[j] && std::abs((int)j % ww - xe) <= 1) { seen[j] = 1; q.push_back((int)j); ra = std::min(ra, (int)j / ww); rb = std::max(rb, (int)j / ww); }
        const int r0 = (ra + rb) / 2;
        bool bad = false;
        for (size_t qi = 0; qi < q.size() && !bad; qi++) {
            const int r = q[qi] / ww, c = q[qi] % ww;
            for (int dr = -1; dr <= 1 && !bad; dr++) for (int dc = -1; dc <= 1; dc++) {
                const int rr = r + dr, cc = c + dc;
                if (rr < 0 || rr >= wh || cc < 0 || cc >= ww) continue;
                const int k = rr * ww + cc;
                if (cover[k] && !p[q[qi]]) { bad = true; break; }   // part of a letter the font explains
                if (seen[k] || I[k] <= 0 || p[k] || cover[k]) continue;
                seen[k] = 1;
                if (std::abs(cc - xe) > reach || std::abs(rr - r0) > reach) { bad = true; break; }
                got.push_back(k); q.push_back(k);
            }
        }
        // (a pixel or two where the pen meets a slash or a letter is no flick)
        if (bad || got.size() < 3) continue;
        int ga = wh, gb = -1; for (int k : got) { ga = std::min(ga, k / ww); gb = std::max(gb, k / ww); }
        if (gb - ga + 1 > kHookH * th) continue;
        for (int k : got) { p[k] = 1; lb.at<uchar>(k / ww, k % ww) = 1; }
    }
}

// 1: a strike; 0: not; 2 (first pass only): failed only for showing too little beside its letters or for
// too few of them, judged again beside the accepted strikes on its printed line
inline int Judge(const Page &P, int s, int x, int y, int w, int h, bool ruled, bool shortRun = false) {
    const int W = P.W, H = P.H, th = P.th;
    const auto &ink = *P.ink; const auto &segB = *P.segB; const auto &pm = *P.printMask; const auto &ls = *P.ls;
    const auto &glyphs = *P.glyphs;
    const int x0 = std::max(0, x - th), x1 = std::min(W, x + w + th);
    const int y0 = std::max(0, y - (int)(1.2 * th)), y1 = std::min(H, y + h + (int)(1.2 * th));
    const int ww = x1 - x0, wh = y1 - y0, wn = ww * wh;
    std::vector<float> I(wn, 0); std::vector<uchar> sg(wn), own(wn);
    double inkSum = 0;
    for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) {
        const int i = (y0 + r) * W + x0 + c, j = r * ww + c;
        if (ink[i]) { I[j] = 1; inkSum++; }
        sg[j] = segB[i] ? 1 : 0; own[j] = ls[i] == s;
    }
    // pictures and filled boxes are dense with ink; a line of text is mostly paper
    if (inkSum / wn > 0.3) return 0;
    cv::Mat sgM(wh, ww, CV_8U, sg.data()), d5;
    cv::dilate(sgM, d5, cv::Mat::ones(5, 5, CV_8U));
    // bold print: its strokes are thicker than the body font's, and the bank holds no bold letter
    {
        cv::Mat rest = cv::Mat::zeros(wh, ww, CV_8U); int cnt = 0;
        for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++)
            if (I[r * ww + c] > 0 && !d5.at<uchar>(r, c) && pm[(y0 + r) * W + x0 + c]) { rest.at<uchar>(r, c) = 1; cnt++; }
        if (cnt > 20 && AreaWidth(rest) > 1.2 * P.wbank) return 0;
    }
    // the window seen off the pen: ie the ink, idM with 1 px of slack, iClean away from any line
    cv::Mat iM(wh, ww, CV_32F, I.data()), cleanH(wh, ww, CV_32F), ie(wh, ww, CV_32F), iClean(wh, ww, CV_32F), onl(wh, ww, CV_32F);
    for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) {
        const int j = r * ww + c;
        cleanH.at<float>(r, c) = sg[j] ? 0.f : 1.f;
        ie.at<float>(r, c) = sg[j] ? 0.f : I[j];
        iClean.at<float>(r, c) = d5.at<uchar>(r, c) ? 0.f : I[j];
        onl.at<float>(r, c) = sg[j];
    }
    cv::Mat idM; cv::dilate(iM, idM, cv::Mat::ones(3, 3, CV_8U)); idM = idM.mul(cleanH);
    std::vector<Hit> hits;
    for (int gi = 0; gi < (int)glyphs.size(); gi++) {
        const Glyph &g = glyphs[gi];
        if (g.h > wh || g.w > ww) continue;
        // staged: each later match only when some place still passes (same result, far fewer matches)
        int rc;
        const auto den = Match(cleanH, g.t, &rc); const auto ex = Match(ie, g.t, &rc);
        bool any = false;
        for (size_t i = 0; i < den.size() && !any; i++) any = den[i] >= 0.5 * g.n && ex[i] / std::max((double)den[i], 1.0) >= 0.8;
        if (!any) continue;
        const auto hd = Match(idM, g.t, &rc);
        std::vector<uchar> pass(den.size(), 0); any = false;
        for (size_t i = 0; i < den.size(); i++) {
            const double d = std::max((double)den[i], 1.0);
            pass[i] = den[i] >= 0.5 * g.n && ex[i] / d >= 0.8 && hd[i] / d >= 0.97; any |= pass[i];
        }
        if (!any) continue;
        const auto xt = Match(iClean, g.r, &rc);
        std::vector<uchar> ok(den.size(), 0); any = false;
        for (size_t i = 0; i < den.size(); i++) { ok[i] = pass[i] && xt[i] / (*P.rSum)[gi] <= 0.1; any |= ok[i]; }
        if (!any) continue;
        const auto op = Match(onl, g.t, &rc);
        for (size_t i = 0; i < den.size(); i++) if (ok[i]) {
            const double d = std::max((double)den[i], 1.0);
            hits.push_back({hd[i] / d - 3 * xt[i] / (*P.rSum)[gi], g.n, (int)(i % rc), (int)(i / rc), gi, (double)op[i], ex[i] / d, (double)ex[i]});
        }
    }
    std::stable_sort(hits.begin(), hits.end(), [](const Hit &a, const Hit &b) {
        const double ra = -std::floor(a.sc * 100 + 0.5) / 100.0, rb = -std::floor(b.sc * 100 + 0.5) / 100.0;
        if (ra != rb) return ra < rb;
        return -a.n < -b.n;
    });
    // a letter the pen crosses ("o") is no other letter that claims the pen's pixels ("e"): of two
    // letters in one place that fit the clean ink as exactly, the one that explains more of it
    // the line runs on out of the letter on both sides at its height: what it draws inside may be the line's,
    // not a crossbar ("o" struck through, not "e")
    auto through = [&](const Hit &f) {
        const Glyph &g = glyphs[f.g]; bool l = false, r = false;
        for (int rr = f.y; rr < std::min(wh, f.y + g.h); rr++) {
            for (int c = std::max(0, f.x - 2); c < f.x; c++) l |= own[rr * ww + c] != 0;
            for (int c = f.x + g.w; c < std::min(ww, f.x + g.w + 2); c++) r |= own[rr * ww + c] != 0;
        }
        return l && r;
    };
    // the line's rise across the letter's middle: 2 px or more is no level crossbar
    auto slant = [&](const Hit &f) {
        const Glyph &g = glyphs[f.g]; const int third = std::max(1, g.w / 3);
        auto mid = [&](int c0, int c1, double &out) {
            std::vector<double> rs;
            for (int c = std::max(0, c0); c < std::min(ww, c1); c++) for (int r = f.y; r < std::min(wh, f.y + g.h); r++) if (own[r * ww + c]) rs.push_back(r);
            if (rs.empty()) return false;
            out = Median(rs); return true;
        };
        double l, r, c;
        if (!mid(f.x, f.x + third, l) || !mid(f.x + g.w - third, f.x + g.w, r)) return false;
        // ...through the letter's middle, not along its foot (an underline run into the letters)
        if (!mid(f.x, f.x + g.w, c)) return false;
        return std::abs(r - l) >= 2.0 && c >= f.y + 0.25 * g.h && c <= f.y + 0.75 * g.h;
    };
    // what the line draws inside the letter runs on in the line's own direction, fitted on its run either side
    // (a crossbar is level: a line not level by 1 px across the letter that the inside follows is the line's)
    auto inLine = [&](const Hit &f) {
        const Glyph &g = glyphs[f.g];
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int r = 0; r < wh; r++) for (int c = std::max(0, f.x - 2 * g.w); c < std::min(ww, f.x + 3 * g.w); c++) {
            if ((c >= f.x && c < f.x + g.w) || !own[r * ww + c]) continue;
            n++; sx += c; sy += r; sxx += (double)c * c; sxy += (double)c * r;
        }
        const double den = n * sxx - sx * sx;
        if (n < 6 || den <= 0) return false;
        const double k = (n * sxy - sx * sy) / den, c0 = (sy - k * sx) / n;
        if (std::abs(k) * g.w < 1.0) return false;
        std::vector<double> res;
        for (int c = f.x + 1; c < std::min(ww, f.x + g.w - 1); c++) for (int r = f.y; r < std::min(wh, f.y + g.h); r++) if (own[r * ww + c]) res.push_back(std::abs(r - (k * c + c0)));
        return res.size() >= 3 && Median(res) <= 1.0;
    };
    // ink beside the line that letter b holds and letter a does not (within 1 px)
    auto more = [&](const Hit &b, const Hit &a) {
        const Glyph &gb = glyphs[b.g], &ga = glyphs[a.g]; int n = 0;
        for (int r = 0; r < gb.h; r++) for (int c = 0; c < gb.w; c++) {
            if (!gb.bits[r * gb.w + c]) continue;
            const int yy = b.y + r, xx = b.x + c, j = yy * ww + xx;
            if (I[j] <= 0 || sg[j]) continue;
            bool inA = false;
            for (int dr = -1; dr <= 1; dr++) for (int dc = -1; dc <= 1; dc++) {
                const int ar = yy + dr - a.y, ac = xx + dc - a.x;
                if (ar >= 0 && ar < ga.h && ac >= 0 && ac < ga.w && ga.bits[ar * ga.w + ac]) inA = true;
            }
            n += !inA;
        }
        return n;
    };
    std::vector<Hit> sw; sw.reserve(hits.size());
    for (const Hit &f : hits) {
        Hit best = f; const bool thr = through(f);
        for (const Hit &g2 : hits) {   // in the sorted order, as the prototype
            if (std::abs(g2.x - f.x) > 1 || std::abs(g2.y - f.y) > 1) continue;
            const Glyph &a = glyphs[g2.g], &b = glyphs[f.g];
            if (g2.onpen >= best.onpen - 2) continue;
            if (std::abs(a.h - b.h) > 1 || std::abs(a.w - b.w) > 1) continue;
            if (g2.exact >= f.exact - 0.02 && g2.offn >= best.offn + 2) best = g2;
        }
        // a closed letter the line runs through in its own direction (slanting, or on the line fitted either side): of
        // the letters here, the one with least of it on the line, half as much or less, that leaves next to none
        // of the ink beside the line this one holds unexplained (an "o" struck through) — whatever the order the
        // hits came in; judged against this hit and the one it gave way to above
        if (thr && glyphs[f.g].closed && (slant(f) || inLine(f))) {
            const Hit *o = nullptr;
            const Hit *refs[2] = {&f, &best};
            for (const Hit *ref : refs) {
                const Glyph &gf = glyphs[ref->g];
                for (const Hit &g2 : hits) {
                    if (std::abs(g2.x - f.x) > 1 || std::abs(g2.y - f.y) > 1) continue;
                    const Glyph &a = glyphs[g2.g];
                    if (std::abs(a.h - gf.h) > 1 || std::abs(a.w - gf.w) > 1 || g2.exact < ref->exact - 0.05 || g2.onpen > 0.5 * ref->onpen || more(*ref, g2) > 4) continue;
                    if (!o || g2.onpen < o->onpen || (g2.onpen == o->onpen && g2.exact > o->exact)) o = &g2;
                }
            }
            if (o) best = *o;
        }
        Hit o = best; o.sc = f.sc; sw.push_back(o);
    }
    // a letter fitted inside a bigger one ("o" in a "d"'s bowl) gives way to the bigger one fitting as well
    std::vector<Hit> pick;
    auto bit = [&](const Hit &q, int r, int c) { const Glyph &g = glyphs[q.g]; const int rr = r - q.y, cc = c - q.x;
        return rr >= 0 && rr < g.h && cc >= 0 && cc < g.w && g.bits[rr * g.w + cc]; };
    for (const Hit &f : sw) {
        const Glyph &g = glyphs[f.g];
        std::vector<size_t> over;
        for (size_t k = 0; k < pick.size(); k++) {
            const Hit &q = pick[k]; const Glyph &gq = glyphs[q.g]; int n = 0;
            for (int r = 0; r < gq.h; r++) for (int c = 0; c < gq.w; c++) if (gq.bits[r * gq.w + c] && bit(f, q.y + r, q.x + c)) n++;
            if (n > 0.25 * std::min(gq.n, g.n)) over.push_back(k);
        }
        if (!over.empty()) {
            // (a sure fit on the first pass; beside the strikes on a line, a looser one: the letters the steps
            // before took for pen, "and")
            bool inside = true;
            for (size_t k : over) {
                const Hit &q = pick[k]; const Glyph &gq = glyphs[q.g]; int n = 0;
                for (int r = 0; r < gq.h; r++) for (int c = 0; c < gq.w; c++) if (gq.bits[r * gq.w + c]) {
                    bool nb = false;
                    for (int dr = -1; dr <= 1; dr++) for (int dc = -1; dc <= 1; dc++) if (bit(f, q.y + r + dr, q.x + c + dc)) nb = true;
                    if (nb) n++;
                }
                if (!(n >= 0.9 * gq.n && g.n >= 1.15 * gq.n && f.sc >= (P.near ? 0.8 : 0.95))) { inside = false; break; }
            }
            if (!inside) continue;
            for (size_t k = over.size(); k-- > 0;) pick.erase(pick.begin() + over[k]);
        }
        pick.push_back(f);
    }
    // on a line a strike was accepted on, a letter of the font standing on that line's baseline is print
    // though the steps before took the whole word for pen ("and /" struck through)
    const double tol = std::max(2.0, 0.12 * th);
    bool hasLine = false; double lineBase = 0;
    if (P.near) {
        std::vector<double> rows;
        for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) if (own[r * ww + c]) rows.push_back(r);
        const double l0 = y0 + Median(rows);
        // the baseline the accepted strikes at this height agree on (their order is the threads')
        std::vector<double> bs; for (const auto &q : *P.near) if (std::abs(l0 - q[0]) <= kPeer * th) bs.push_back(q[1]);
        if (!bs.empty()) { hasLine = true; lineBase = Median(bs); }
    }
    std::vector<uchar> cover(wn, 0), thru(ww, 0), boxed(ww, 0);
    std::vector<double> feet, allFeet; std::vector<cv::Vec3i> placed, whole;
    for (const Hit &f : pick) {
        const Glyph &g = glyphs[f.g];
        int clash = 0;
        for (int r = 0; r < g.h; r++) for (int c = 0; c < g.w; c++) if (g.bits[r * g.w + c] && cover[(f.y + r) * ww + f.x + c]) clash++;
        if (clash > 0.25 * g.n) continue;
        placed.push_back(cv::Vec3i(f.x, f.y, f.g));
        int onPrint = 0;
        for (int r = 0; r < g.h; r++) for (int c = 0; c < g.w; c++) if (g.bits[r * g.w + c]) {
            cover[(f.y + r) * ww + f.x + c] = 1;
            if (pm[(y0 + f.y + r) * W + x0 + f.x + c]) onPrint++;
        }
        for (int c = f.x + 1; c < f.x + g.w - 1; c++) boxed[c] = 1;
        // only letters the mask holds as print bear witness (written letters match the font too)
        const bool byLine = onPrint * 2 < g.n && hasLine && std::abs(y0 + f.y + g.last - lineBase) <= tol;
        if (byLine) whole.push_back(cv::Vec3i(f.x, f.y, f.g));
        if (onPrint * 2 < g.n && !byLine) continue;
        allFeet.push_back(f.y + g.last);
        // columns where the line runs through the middle of this letter's body
        const int b0 = f.y + (int)(0.2 * g.h), b1 = f.y + (int)std::ceil(0.85 * g.h);
        bool crossed = false;
        for (int c = f.x; c < f.x + g.w; c++) for (int r = b0; r < std::min(b1, wh); r++) if (own[r * ww + c]) { thru[c] = 1; crossed = true; }
        if (crossed) feet.push_back(f.y + g.last);
    }
    for (int i = 0; i < wn; i++) if (I[i] == 0) cover[i] = 0;
    // a strike-through crosses print: much of its length lies inside letters' bodies
    std::vector<uchar> cols(ww, 0); std::vector<double> ownRows;
    for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) if (own[r * ww + c]) { cols[c] = 1; ownRows.push_back(r); }
    int nCols = 0, nThru = 0;
    for (int c = 0; c < ww; c++) { nCols += cols[c]; nThru += cols[c] && thru[c]; }
    const int soft = P.near ? 0 : 2;
    if (nThru < 0.3 * nCols) return soft;
    // ...letters of one printed line, standing on one baseline: their own (three or more), or that of the
    // print letters around them (a short strike crosses one or two)
    if (feet.empty()) return soft;
    const double fm = Median(feet), fa = Median(allFeet);
    const double ly = Median(ownRows);
    // an accepted strike at this one's height over letters on its baseline: the writer's same line
    const cv::Vec4d *peer = nullptr;
    if (P.near) for (const auto &q : *P.near) {
        if (std::abs(y0 + ly - q[0]) > kPeer * th || q[1] - (y0 + ly) > kBody * th) continue;
        bool on = false; for (double f : feet) on |= std::abs(y0 + f - q[1]) <= tol;
        if (!on) continue;
        if (!peer || std::abs(y0 + ly - q[0]) < std::abs(y0 + ly - (*peer)[0]) ||
            (std::abs(y0 + ly - q[0]) == std::abs(y0 + ly - (*peer)[0]) && q[1] < (*peer)[1])) peer = &q;
    }
    int nOwn = 0, nAt = 0, nAll = 0;
    for (double f : feet) { nOwn += std::abs(f - fm) <= tol; nAt += std::abs(f - fa) <= tol; }
    for (double f : allFeet) nAll += std::abs(f - fa) <= tol;
    const bool ownOk = feet.size() >= 3 && nOwn >= std::max(3.0, 0.6 * feet.size());
    const bool allOk = allFeet.size() >= 3 && nAt >= std::max(1.0, 0.6 * feet.size()) && nAll >= 3;
    if (!ownOk && !allOk && !peer) return soft;
    std::vector<double> aligned;
    for (double f : feet) if (ownOk || allOk ? std::abs(f - (ownOk ? fm : fa)) <= tol : std::abs(y0 + f - (*peer)[1]) <= tol) aligned.push_back(f);
    // ...and above it: an underline or a printed rule runs at the letters' feet
    if (ly > Median(aligned) + 0.05 * th) return 0;
    // the baseline from every print letter around (a crossed "y" or "g" hangs below it)
    const double base = !ownOk && !allOk ? (*peer)[1] - y0 : allFeet.size() >= 3 ? Median(allFeet) : Median(aligned);
    if (ly > base) return 0;
    // at the baseline itself: a low hand strike, or a printed underline the letters stand on
    if (ruled && ly > base - 0.15 * th) return 0;
    int ownN = 0, ownOpen = 0;
    for (int i = 0; i < wn; i++) if (own[i]) { ownN++; if (!cover[i]) ownOpen++; }
    if (ownOpen < 0.3 * ownN) return 0;
    // this line only: its window may hold other lines (a frame's edge) that were not judged here
    cv::Mat lineM(wh, ww, CV_8U, own.data()), lb;
    cv::dilate(lineM, lb, cv::Mat::ones(3, 3, CV_8U));
    std::vector<uchar> p(wn);
    for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) { const int j = r * ww + c; p[j] = I[j] > 0 && lb.at<uchar>(r, c) && !cover[j]; }
    // the pen shows along its length (between letters, past their strokes); crumbs left inside bold
    // print do not
    std::vector<uchar> show(ww, 0);
    for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) if (p[r * ww + c] && own[r * ww + c]) show[c] = 1;
    int nShow = 0; for (int c = 0; c < ww; c++) nShow += show[c];
    // the strike's own ink past the straight run the opening found: its ends and the bends between,
    // followed along the line while it stays thin (a letter's stem stops it) and no letter explains it
    // (through the letters' bodies, well clear of their feet: a low line would cross into tails)
    const std::vector<uchar> ext = Trace(I, own, cover, ww, wh, th, ly <= base - 0.3 * th ? kStem : 0.0);
    // a strike the steps before already took for pen, failed below only because it shows little beside
    // them: its ends and bends, which they left as print
    int ownPen = 0;
    for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) ownPen += own[r * ww + c] && !pm[(y0 + r) * W + x0 + c];
    const bool hwLine = ownPen >= kHwx * ownN;
    const std::vector<uchar> p0 = p;
    auto hwx = [&]() {
        if (hwLine) for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) {
            const int i = (y0 + r) * W + x0 + c, j = r * ww + c;
            if ((p0[j] || ext[j]) && pm[i]) (*P.pen)[i] = 1;
        }
        return 0;
    };
    // a short strike shows little beside its letters: one on a line a strike was accepted on, at its height
    bool lone = peer != nullptr;
    if (P.near && !lone) for (const auto &q : *P.near) lone |= std::abs(y0 + ly - q[0]) <= kPeer * th && std::abs(y0 + base - q[1]) <= tol && base - ly <= kBody * th;
    auto shyOne = [&]() { if (!P.near) { std::lock_guard<std::mutex> lk(*P.mu); P.shy->push_back(cv::Vec4d(y0 + ly, y0 + base, x0, x1)); } };
    if (nShow < 0.4 * nCols && !lone) { shyOne(); hwx(); return soft; }
    for (int j = 0; j < wn; j++) if (ext[j]) { p[j] = 1; lb.at<uchar>(j / ww, j % ww) = 1; show[j % ww] = 1; }
    // ...and in open paper between or beyond the letters: no print stroke stands in that column (two
    // "e"s side by side make a level run of crossbars; a capital the bank lacks, "B", is not boxed
    // but its stems still stand there)
    std::vector<uchar> fr(ww); for (int c = 0; c < ww; c++) fr[c] = !boxed[c];
    for (int r = 0; r < wh; r++) {
        if (std::abs(r - ly) > kGB * th) continue;
        for (int c = 0; c < ww; c++) if (pm[(y0 + r) * W + x0 + c] && !lb.at<uchar>(r, c)) fr[c] = 0;
    }
    int nFree = 0; for (int c = 0; c < ww; c++) nFree += show[c] && fr[c];
    // (a short run must still show in open paper, if less: a crossbar at the strike's height shows none)
    if (shortRun && nFree < 0.25 * th) {
        // ...or between two letters, where the only ink from the line's feet up to its small letters' top is the
        // run itself, thin (a strike from a slash into its word: print joins no letters there)
        const int thickR = std::max(1, (int)std::lround((double)ownN / std::max(1, nCols)));
        const int top = std::max(0, (int)std::lround(base - 0.8 * th)), bot = std::min(wh - 1, (int)std::lround(base));
        int thin = 0;
        for (int c = 0; c < ww; c++) {
            if (!cols[c] || boxed[c]) continue;
            int n = 0, ownHere = 0;
            for (int r = top; r <= bot; r++) if (I[r * ww + c] > 0) { n++; if (lb.at<uchar>(r, c)) ownHere++; }
            if (n >= 1 && n <= thickR + 1 && ownHere == n) thin++;
        }
        if (thin < 0.4 * th) return 0;
    }
    if (nFree < 0.5 * th && !lone) { shyOne(); hwx(); return soft; }
    Hooks(p, lb, I, cover, ww, wh, th);
    // ink inside a letter the line runs through and out of on both sides, off the letter's strokes and by the line
    // (the strike's own width inside an "o"): the pen's, though the line's run (a pixel thick) missed it
    for (const cv::Vec3i &pl : placed) {
        const Glyph &g = glyphs[pl[2]];
        bool inL = false, inR = false;
        for (int r = pl[1]; r < std::min(wh, pl[1] + g.h); r++) {
            for (int c = std::max(0, pl[0] - 2); c < pl[0]; c++) inL |= own[r * ww + c] != 0;
            for (int c = pl[0] + g.w; c < std::min(ww, pl[0] + g.w + 2); c++) inR |= own[r * ww + c] != 0;
        }
        if (!inL || !inR) continue;
        for (int r = 0; r < g.h; r++) for (int c = 0; c < g.w; c++) {
            if (!g.ring[r * g.w + c]) continue;
            const int rr = pl[1] + r, cc = pl[0] + c, j = rr * ww + cc;
            if (I[j] <= 0 || cover[j]) continue;
            // (clear of the letter's strokes by a pixel: a bold letter's edge past the bank's thinner one is not)
            bool edge = false;
            for (int dr = -1; dr <= 1; dr++) for (int dc = -1; dc <= 1; dc++) { const int r2 = r + dr, c2 = c + dc;
                if (r2 >= 0 && r2 < g.h && c2 >= 0 && c2 < g.w && g.bits[r2 * g.w + c2]) edge = true; }
            if (edge) continue;
            bool byLine = false;
            for (int dr = -2; dr <= 2; dr++) { const int r2 = rr + dr; if (r2 >= 0 && r2 < wh && lb.at<uchar>(r2, cc)) byLine = true; }
            if (byLine) p[j] = 1;
        }
    }
    // a letter only this line's baseline shows as print is the font's letter whole, pen or not on its strokes
    // (a pixel off its print along the strike is still the letter's)
    std::vector<uchar> wholeBits(wn, 0);
    for (const cv::Vec3i &pl : whole) {
        const Glyph &g = glyphs[pl[2]];
        for (int r = 0; r < g.h; r++) for (int c = 0; c < g.w; c++) if (g.bits[r * g.w + c]) {
            // on the line, its outline only: a stroke inside it there (an "e"'s crossbar) may be the line itself
            // running through an "o"
            const bool edge = r == 0 || c == 0 || r == g.h - 1 || c == g.w - 1 || g.ring[r * g.w + c - 1] || g.ring[r * g.w + c + 1] ||
                g.ring[(r - 1) * g.w + c] || g.ring[(r + 1) * g.w + c] ||
                (!g.bits[r * g.w + c - 1] && !g.ring[r * g.w + c - 1]) || (!g.bits[r * g.w + c + 1] && !g.ring[r * g.w + c + 1]);
            for (int dr = -1; dr <= 1; dr++) for (int dc = -1; dc <= 1; dc++) {
                const int rr = pl[1] + r + dr, cc = pl[0] + c + dc;
                if (rr < 0 || rr >= wh || cc < 0 || cc >= ww) continue;
                const int j = rr * ww + cc; const bool onLine = lb.at<uchar>(rr, cc) != 0;
                if (onLine && !edge) continue;
                // (1 px of slack off the line where the mask holds print; none on it, nor on the pen beside)
                if ((dr == 0 && dc == 0) || (!onLine && pm[(y0 + rr) * W + x0 + cc])) wholeBits[j] = 1;
            }
        }
    }
    for (int j = 0; j < wn; j++) if (wholeBits[j] && I[j] > 0) p[j] = 0;
    { std::lock_guard<std::mutex> lk(*P.mu); P.peers->push_back(cv::Vec4d(y0 + ly, y0 + base, x0, x1)); }
    for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) {
        const int i = (y0 + r) * W + x0 + c, j = r * ww + c;
        if (p[j]) (*P.pen)[i] = 1;
        if (cover[j]) (*P.prt)[i] = 1;
        if (lb.at<uchar>(r, c)) (*P.lines)[i] = 1;
    }
    // ...all of it back: as print off the line, as print under the pen on it (redrawn at the print's weight)
    for (int j = 0; j < wn; j++) if (wholeBits[j] && I[j] > 0) {
        const int i = (y0 + j / ww) * W + x0 + j % ww;
        if (lb.at<uchar>(j / ww, j % ww)) (*P.paint)[i] = 1; else (*P.rest)[i] = 1;
    }
    // the letters' strokes the pen runs along (an "e"'s crossbar): print under the pen — of letters that show
    // mostly beside the line (a dash-like letter fitted onto the pen's own end shows nothing there)
    std::vector<uchar> inLetter(ww, 0);
    for (const cv::Vec3i &pl : placed) {
        const Glyph &g = glyphs[pl[2]]; int on = 0;
        for (int r = 0; r < g.h; r++) for (int c = 0; c < g.w; c++) on += g.bits[r * g.w + c] && lb.at<uchar>(pl[1] + r, pl[0] + c);
        if (on > 0.7 * g.n) continue;
        for (int c = pl[0]; c < pl[0] + g.w; c++) inLetter[c] = 1;
        for (int r = 0; r < g.h; r++) for (int c = 0; c < g.w; c++) {
            const int j = (pl[1] + r) * ww + pl[0] + c;
            if (g.bits[r * g.w + c] && I[j] > 0 && lb.at<uchar>(pl[1] + r, pl[0] + c) && !p[j]) (*P.und)[(y0 + pl[1] + r) * W + x0 + pl[0] + c] = 1;
        }
    }
    // ...and between the letters the line is the pen's alone: no print under it there (the steps before may
    // take a strike's start between a slash and a letter for print through the pen), unless a stroke stands
    // across it (a letter the bank lacks)
    const int thick = std::max(1, (int)std::lround((double)ownN / std::max(1, nCols)));
    for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) {
        const int j = r * ww + c;
        if (inLetter[c] || !lb.at<uchar>(r, c) || I[j] <= 0) continue;
        int a0 = r, b0 = r;
        while (a0 > 0 && I[(a0 - 1) * ww + c] > 0) a0--;
        while (b0 < wh - 1 && I[(b0 + 1) * ww + c] > 0) b0++;
        if (b0 - a0 + 1 <= thick + 1) (*P.gap)[(y0 + r) * W + x0 + c] = 1;
    }
    return 1;
}

// Below a struck printed line: ink hanging under the letters' feet that no letter of the font hangs there (the
// tail of a "g", "y", "p") is the writer's — a tick down from the strike, a loop under a word.
// `lines`: the accepted strikes' height, baseline and window columns; `rules`: printed rules (left alone).
inline void Hanging(const std::vector<cv::Vec4d> &lines, int th, int W, int H, const std::vector<uchar> &ink,
                    const std::vector<uchar> &rules, const std::vector<uchar> &printMask, const std::vector<Glyph> &glyphs,
                    double wbank, const std::function<bool(double, double &)> &xTop, std::vector<uchar> &pen,
                    std::vector<uchar> &hang) {
    if (lines.empty()) return;
    const double tol = std::max(2.0, 0.12 * th);
    // one printed line: the strikes on one baseline, across the columns their windows span
    std::vector<cv::Vec4d> ls = lines;
    std::sort(ls.begin(), ls.end(), [](const cv::Vec4d &a, const cv::Vec4d &b) { return a[1] < b[1]; });
    std::vector<cv::Vec3d> rows;
    for (const auto &l : ls) {
        if (!rows.empty() && std::abs(l[1] - rows.back()[0]) <= tol) { rows.back()[1] = std::min(rows.back()[1], l[2]); rows.back()[2] = std::max(rows.back()[2], l[3]); }
        else rows.push_back(cv::Vec3d(l[1], l[2], l[3]));
    }
    auto inkAt = [&](int y, int x) { return y >= 0 && y < H && x >= 0 && x < W && ink[y * W + x]; };
    // ink with a pixel of slack, for the letters fitted over the pieces
    cv::Mat inkD; cv::dilate(cv::Mat(H, W, CV_8U, const_cast<uchar *>(ink.data())), inkD, cv::Mat::ones(3, 3, CV_8U));
    auto nearInk = [&](int y, int x) { return y >= 0 && y < H && x >= 0 && x < W && inkD.data[y * W + x]; };
    auto freeInk = [&](int y, int x) { return inkAt(y, x) && !rules[y * W + x]; };
    for (const auto &rw : rows) {
        const int base = (int)std::lround(rw[0]), xa = std::max(0, (int)rw[1]), xb = std::min(W, (int)rw[2]);
        const int y0 = base + std::max(2, (int)std::lround(0.15 * th)) + 1, y1 = std::min(H, base + (int)std::lround(1.4 * th));
        std::vector<uchar> seen((size_t)W * H, 0);
        for (int y = y0; y < y1; y++) for (int x = xa; x < xb; x++) {
            const int i0 = y * W + x;
            // under the feet a letter fitted there is no witness (a stem fits a tick): the tail test is
            if (!freeInk(y, x) || seen[i0]) continue;
            seen[i0] = 1;
            // the hanging piece: ink below the feet, off the printed rules
            std::vector<int> comp; std::deque<int> q{i0};
            while (!q.empty()) {
                const int i = q.front(); q.pop_front(); comp.push_back(i); const int cy = i / W, cx = i % W;
                for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                    const int yy = cy + dy, xx = cx + dx;
                    if (yy < y0 || yy >= y1 || xx < xa || xx >= xb || !freeInk(yy, xx)) continue;
                    const int j = yy * W + xx;
                    if (!seen[j]) { seen[j] = 1; q.push_back(j); }
                }
            }
            int top = H, cyb = 0, cx0 = W, cx1 = 0;
            for (int i : comp) { top = std::min(top, i / W); cyb = std::max(cyb, i / W); cx0 = std::min(cx0, i % W); cx1 = std::max(cx1, i % W); }
            // ...hanging from this line's letters, not the next line's tops
            if (top > y0) continue;
            // a comma or a full stop's speck: too small to tell
            if (comp.size() < 0.4 * th || cyb - base < 0.3 * th) continue;
            // a tailed letter: its top at the small letters' top on this line (measured; a "/" hanging below the
            // line stands as tall as the capitals, an "ro" with a flick down is a "p" set too low), its tail on
            // this piece; what it holds of the piece is print, the rest the pen's (a tick, or a line run into a
            // "g"'s tail)
            double xt; const bool hasXt = xTop(rw[0], xt);
            const int xt0 = hasXt ? (int)std::lround(xt) - 1 : base - (int)std::lround(1.15 * th);
            const int xt1 = hasXt ? (int)std::lround(xt) + 1 : base - (int)std::lround(0.75 * th);
            std::vector<uchar> best; int bestN = 0, bestLow = 0;
            for (const Glyph &g : glyphs) {
                // (tailed letters are wide; a stem set low fits any flick)
                if (g.h < 1.2 * th || g.w < 0.4 * th) continue;
                for (int gy = xt0; gy <= xt1; gy++) {
                    if (gy + g.last < y0 || gy + g.last > y1 + 1) continue;
                    for (int gx = cx0 - g.w + 1; gx <= cx1; gx++) {
                        int miss = 0; const double most = 0.05 * g.n;
                        for (int rr = 0; rr < g.h && miss <= most; rr++) for (int cc = 0; cc < g.w; cc++)
                            if (g.bits[rr * g.w + cc] && !nearInk(gy + rr, gx + cc) && ++miss > most) break;
                        if (miss > most) continue;
                        // ...its bowls open: no print inside the letter (a pen stroke through it is no matter)
                        int inside = 0;
                        for (int rr = 0; rr < g.h; rr++) for (int cc = 0; cc < g.w; cc++) if (g.ring[rr * g.w + cc]) {
                            const int yy = gy + rr, xx = gx + cc;
                            if (inkAt(yy, xx) && printMask[yy * W + xx] && !pen[yy * W + xx]) inside++;
                        }
                        if (inside > 0.1 * g.ringN) continue;
                        // ...its body on print, not on the pen (an "r" a strike and a flick run into is no "p")
                        int body = 0, onP = 0;
                        for (int rr = 0; rr < g.h; rr++) for (int cc = 0; cc < g.w; cc++) {
                            const int yy = gy + rr, xx = gx + cc;
                            if (!g.bits[rr * g.w + cc] || yy >= y0) continue;
                            body++; bool pr = false;
                            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                                const int y2 = yy + dy, x2 = xx + dx;
                                if (inkAt(y2, x2) && printMask[y2 * W + x2] && !pen[y2 * W + x2]) pr = true;
                            }
                            onP += pr;
                        }
                        if (onP < 0.8 * body) continue;
                        std::vector<uchar> held(comp.size(), 0); int n = 0;
                        for (size_t k = 0; k < comp.size(); k++) {
                            const int yy = comp[k] / W - gy, xx = comp[k] % W - gx;
                            for (int dy = -1; dy <= 1 && !held[k]; dy++) for (int dx = -1; dx <= 1; dx++) {
                                const int r2 = yy + dy, c2 = xx + dx;
                                if (r2 >= 0 && r2 < g.h && c2 >= 0 && c2 < g.w && g.bits[r2 * g.w + c2]) { held[k] = 1; break; }
                            }
                            n += held[k];
                        }
                        // (of the letters reaching the piece's foot when any does: a "y" before an "a" holding more of it)
                        const bool reach = gy + g.last >= cyb - 1, had = !best.empty() && bestLow >= cyb - 1;
                        if ((reach && !had) || (reach == had && n > bestN)) { bestN = n; best = held; bestLow = gy + g.last; }
                    }
                }
            }
            // ...a letter's tail stops at its own foot: ink running on deeper is no tail of it, and the piece is the
            // pen's (a flick from an "r" an "ro" set as a "p" would half hold) — where the line's small letters'
            // top is measured (the letters set at it); with it guessed, only what no letter holds
            if (!best.empty() && hasXt && cyb > bestLow + 1) best.clear();
            std::vector<int> rest; int low = 0;
            for (size_t k = 0; k < comp.size(); k++) if (best.empty() || !best[k]) { rest.push_back(comp[k]); low = std::max(low, comp[k] / W); }
            // (with the line's letters' top guessed, the tail test is loose: only a sizeable rest is the pen's)
            if (rest.size() < (hasXt ? 0.4 : 1.0) * th || low - base < 0.3 * th) continue;
            // a hand line is as thin as the body font; a bold letter's tail the bank lacks is not
            int rx0 = W, ry0 = H, rx1 = 0;
            for (int i : rest) { rx0 = std::min(rx0, i % W); rx1 = std::max(rx1, i % W); ry0 = std::min(ry0, i / W); }
            cv::Mat rm = cv::Mat::zeros(low - ry0 + 1, rx1 - rx0 + 1, CV_8U);
            for (int i : rest) rm.at<uchar>(i / W - ry0, i % W - rx0) = 1;
            if (AreaWidth(rm) > 1.25 * wbank) continue;
            for (int i : rest) { pen[i] = 1; hang[i] = 1; }
            // ...and on up to the letters' feet: nothing printed hangs below the line but a tailed letter's tail,
            // so the flick's start under the feet goes too
            std::vector<uchar> held((size_t)W * H, 0);
            if (!best.empty()) for (size_t k = 0; k < comp.size(); k++) if (best[k]) held[comp[k]] = 1;
            std::deque<int> up(rest.begin(), rest.end());
            while (!up.empty()) {
                const int i = up.front(); up.pop_front(); const int cy = i / W, cx = i % W;
                for (int dy = -1; dy <= 0; dy++) for (int dx = -1; dx <= 1; dx++) {
                    const int yy = cy + dy, xx = cx + dx;
                    if (yy <= base || yy >= y0 || !freeInk(yy, xx)) continue;
                    const int j = yy * W + xx;
                    if (pen[j] || held[j]) continue;
                    pen[j] = 1; hang[j] = 1; up.push_back(j);
                }
            }
        }
    }
}

// pen, glyph-explained print and accepted lines on `img`; false when the page has no font to go by
inline bool Explain(const cv::Mat &img, const std::vector<uchar> &printMask, std::vector<uchar> &pen,
                    std::vector<uchar> &prt, std::vector<uchar> &lines, std::vector<uchar> &und, std::vector<uchar> &gap, std::vector<uchar> &rest,
                    std::vector<uchar> &hang, std::vector<uchar> &paint) {
    const int W = img.cols, H = img.rows, N = W * H;
    cv::Mat inkM;
    {
        cv::Mat g, bg; cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
        cv::morphologyEx(g, bg, cv::MORPH_CLOSE, cv::Mat::ones(25, 25, CV_8U));
        cv::subtract(bg, g, g); cv::threshold(g, inkM, 60, 1, cv::THRESH_BINARY);
    }
    std::vector<uchar> ink(inkM.begin<uchar>(), inkM.end<uchar>());
    cv::Mat lab, st, ce;
    const int nc = cv::connectedComponentsWithStats(inkM, lab, st, ce, 8, CV_32S);
    std::vector<int> hs;
    for (int k = 1; k < nc; k++) if (st.at<int>(k, 4) >= 15 && st.at<int>(k, 3) < H / 20.0) hs.push_back(st.at<int>(k, 3));
    if (hs.empty()) return false;
    std::sort(hs.begin(), hs.end());
    const int th = hs[hs.size() / 2];
    const int L = (int)RoundHalfUp(1.6 * th);
    // straight runs of ink longer than a letter, level to +-12 degrees
    cv::Mat seg = cv::Mat::zeros(H, W, CV_8U);
    for (double a = -12.0; a <= 12.0; a += 2.0) {
        cv::Mat k = cv::Mat::zeros(L + 2, L + 2, CV_8U), o; const double c = (L + 1) / 2.0, t = std::tan(a * CV_PI / 180);
        for (int x = 0; x < L; x++) k.at<uchar>((int)RoundHalfUp(c + (x - c) * t), x) = 1;
        cv::morphologyEx(inkM, o, cv::MORPH_OPEN, k); seg |= o;
    }
    cv::Mat segD; cv::dilate(seg, segD, cv::Mat::ones(3, 3, CV_8U));
    std::vector<float> chroma(N);
    {
        cv::Mat lb; cv::cvtColor(img, lb, cv::COLOR_BGR2Lab);
        cv::Mat c(H, W, CV_32F);
        for (int y = 0; y < H; y++) {
            const cv::Vec3b *lp = lb.ptr<cv::Vec3b>(y); float *cp = c.ptr<float>(y);
            for (int x = 0; x < W; x++) { const double a = lp[x][1] - 128.0, b = lp[x][2] - 128.0; cp[x] = (float)std::sqrt(a * a + b * b); }
        }
        cv::blur(c, c, cv::Size(3, 3)); std::copy(c.begin<float>(), c.end<float>(), chroma.begin());
    }
    // printed rules and frame edges: long nearly level ink once small breaks are bridged
    cv::Mat rules;
    {
        cv::Mat bridged; cv::morphologyEx(inkM, bridged, cv::MORPH_CLOSE, cv::Mat::ones(1, 5, CV_8U));
        const int LR = 14 * th, rows = LR / 20 * 2 + 3;
        rules = cv::Mat::zeros(H, W, CV_8U);
        for (int a = -2; a <= 2; a++) {
            cv::Mat k = cv::Mat::zeros(rows, LR, CV_8U), o; const double t = std::tan(a * CV_PI / 180);
            for (int x = 0; x < LR; x++) k.at<uchar>((int)RoundHalfUp(rows / 2 + (x - LR / 2.0) * t), x) = 1;
            cv::morphologyEx(bridged, o, cv::MORPH_OPEN, k); rules |= o;
        }
        cv::dilate(rules, rules, cv::Mat::ones(3, 3, CV_8U)); rules &= inkM;
    }
    // the bank: letter-sized print pieces off the lines whose shape the page prints three times or more
    struct Cand { int w, h; std::vector<float> v; cv::Mat m; };
    std::vector<Cand> cand;
    for (int k = 1; k < nc; k++) {
        const int x = st.at<int>(k, 0), y = st.at<int>(k, 1), bw = st.at<int>(k, 2), bh = st.at<int>(k, 3), a = st.at<int>(k, 4);
        if (a < 12 || bh < 0.4 * th || bh > 1.7 * th || bw > 2.2 * th) continue;
        bool touch = false; int pc = 0, cnt = 0;
        cv::Mat m = cv::Mat::zeros(bh, bw, CV_8U);
        for (int yy = y; yy < y + bh; yy++) for (int xx = x; xx < x + bw; xx++) {
            if (lab.at<int>(yy, xx) != k) continue;
            cnt++; m.at<uchar>(yy - y, xx - x) = 1;
            if (segD.at<uchar>(yy, xx)) touch = true;
            if (printMask[yy * W + xx]) pc++;
        }
        if (touch || pc * 2 < cnt) continue;
        cand.push_back({bw, bh, Shape(m), m});
    }
    std::vector<int> bank;
    for (int i = 0; i < (int)cand.size(); i++) {
        const Cand &c = cand[i]; int tw = 0;
        for (int j = 0; j < (int)cand.size(); j++)
            if (j != i && std::abs(cand[j].w - c.w) <= 1 && std::abs(cand[j].h - c.h) <= 1 && Dot(cand[j].v, c.v) > 0.93f) tw++;
        if (tw < 2) continue;
        bool dup = false;
        for (int b : bank) if (std::abs(cand[b].w - c.w) <= 1 && std::abs(cand[b].h - c.h) <= 1 && Dot(cand[b].v, c.v) > 0.97f) { dup = true; break; }
        if (!dup) bank.push_back(i);
    }
    if (bank.empty()) return false;
    std::vector<double> wts; for (int b : bank) wts.push_back(MaxWeight(cand[b].m));
    const double wm = Median(wts);
    std::vector<Glyph> glyphs, tails; std::vector<double> widths;
    auto glyph = [](const Cand &c) {
        Glyph g; g.w = c.w; g.h = c.h; c.m.convertTo(g.t, CV_32F); g.n = cv::sum(g.t)[0];
        // the letter's hull less the letter: ink there is ink the letter does not explain
        cv::Mat hull = cv::Mat::zeros(c.h, c.w, CV_8U), mc = c.m.clone();
        std::vector<std::vector<cv::Point>> cs; cv::findContours(mc, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        std::vector<cv::Point> all; for (auto &q : cs) all.insert(all.end(), q.begin(), q.end());
        std::vector<cv::Point> hp; cv::convexHull(all, hp);
        cv::fillPoly(hull, std::vector<std::vector<cv::Point>>{hp}, cv::Scalar(1));
        cv::Mat rr; cv::subtract(hull, c.m, rr); rr.convertTo(g.r, CV_32F);
        g.bits.assign(c.m.begin<uchar>(), c.m.end<uchar>()); g.last = 0;
        g.ring.assign(c.w * c.h, 0); g.ringN = 0;
        for (int i = 0; i < c.w * c.h; i++) if (rr.data[i]) { g.ring[i] = 1; g.ringN++; }
        g.ringN = std::max(1, g.ringN);
        // whether the letter closes round a hole (an "e", an "o", an "a"; not an "n" or a "c")
        {
            std::vector<uchar> seen(c.w * c.h, 0); std::deque<int> q;
            for (int i = 0; i < c.w * c.h; i++) { const int r = i / c.w, cc = i % c.w;
                if ((r == 0 || cc == 0 || r == c.h - 1 || cc == c.w - 1) && !g.bits[i]) { seen[i] = 1; q.push_back(i); } }
            while (!q.empty()) { const int i = q.front(); q.pop_front(); const int r = i / c.w, cc = i % c.w;
                const int d[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
                for (auto &dd : d) { const int r2 = r + dd[0], c2 = cc + dd[1];
                    if (r2 < 0 || r2 >= c.h || c2 < 0 || c2 >= c.w) continue;
                    const int j = r2 * c.w + c2; if (!g.bits[j] && !seen[j]) { seen[j] = 1; q.push_back(j); } } }
            int holes = 0; for (int i = 0; i < c.w * c.h; i++) holes += !g.bits[i] && !seen[i];
            g.closed = holes >= 2;
        }
        for (int i = 0; i < c.w * c.h; i++) if (g.bits[i]) g.last = std::max(g.last, i / c.w);
        return g;
    };
    for (size_t bi = 0; bi < bank.size(); bi++) {
        const Cand &c = cand[bank[bi]];
        // tailed letters of every weight the page prints (a bold "g"), for what hangs below a struck line
        if (c.h >= 1.2 * th) tails.push_back(glyph(c));
        if (std::abs(wts[bi] - wm) > 0.25 * wm) continue;
        widths.push_back(AreaWidth(c.m));
        glyphs.push_back(glyph(c));
    }
    const double wbank = Median(widths);
    std::vector<double> rSum; for (auto &g : glyphs) rSum.push_back(std::max(1.0, cv::sum(g.r)[0]));

    cv::Mat sl, sst, sce;
    const int ns = cv::connectedComponentsWithStats(seg, sl, sst, sce, 8, CV_32S);
    std::vector<int> ls(sl.begin<int>(), sl.end<int>());
    std::vector<uchar> segB(seg.begin<uchar>(), seg.end<uchar>()), rl(rules.begin<uchar>(), rules.end<uchar>());
    auto inkAt = [&](int i) { return ink[i] != 0; };
    struct Todo { int s; bool ruled; };
    std::vector<Todo> todo;
    for (int s = 1; s < ns; s++) {
        const int x = sst.at<int>(s, 0), y = sst.at<int>(s, 1), w = sst.at<int>(s, 2), h = sst.at<int>(s, 3);
        if (w > 12 * th || std::max(w, h) < std::max((double)L, kMinLen * th)) continue;   // a strike runs past a letter or so
        std::vector<int> px, py; std::vector<double> chs; int onRule = 0;
        for (int yy = y; yy < y + h; yy++) for (int xx = x; xx < x + w; xx++) {
            const int i = yy * W + xx;
            if (ls[i] != s) continue;
            px.push_back(xx); py.push_back(yy); if (rl[i]) onRule++; chs.push_back(chroma[i]);
        }
        if (onRule * 2 > (int)px.size()) continue;
        // coloured ink is the colour step's; this one is for neutral pens (black, pencil) only
        if (Median(chs) >= 8.0) continue;
        // ...nor a coloured pen stroke run into a printed line (a red curl under a word joining its underline)
        int colored = 0; for (double c : chs) colored += c >= 8.0;
        if (colored >= 0.2 * chs.size()) continue;
        // a hand strike is straight; a printed arc (a clock face, a bracket) bends
        const double m = px.size();
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (size_t i = 0; i < px.size(); i++) { sx += px[i]; sy += py[i]; sxx += (double)px[i] * px[i]; sxy += (double)px[i] * py[i]; }
        const double dn = m * sxx - sx * sx;
        if (px.size() < 2 || dn <= 0) continue;
        const double k = (m * sxy - sx * sy) / dn, c0 = (sy - k * sx) / m;
        double mr = 0;
        if (px.size() > 3) {
            for (size_t i = 0; i < px.size(); i++) mr = std::max(mr, std::abs(py[i] - (k * px[i] + c0)));
            if (mr > 0.35 * th) continue;
        }
        const bool ruled = mr <= 1.0;   // ruler-straight: a printed line (a hand line wavers by a pixel or two)
        // a piece of a long printed rule (an answer line the writing breaks up): the ink runs on past
        // its ends, thin like a rule; a pen stroke stops
        const int ptp = *std::max_element(px.begin(), px.end()) - *std::min_element(px.begin(), px.end());
        const int thick = h < 0.5 * th ? h : std::max(2, (int)RoundHalfUp((double)px.size() / std::max(1, ptp + 1)));
        int run = 0, tot = 0; bool one = false;
        const int ends[2][2] = {{x, -1}, {x + w - 1, 1}};
        for (auto &e : ends) {
            int cy = (int)RoundHalfUp(k * e[0] + c0), r = 0, nn = 0;
            for (int i = 1; i <= 10 * th; i++) {
                const int cx = e[0] + e[1] * i;
                if (cx < 0 || cx >= W) break;
                nn++;
                int hit = -1;
                for (int o : {0, -1, 1}) { const int yy = cy + o; if (yy >= 0 && yy < H && inkAt(yy * W + cx)) { hit = yy; break; } }
                if (hit >= 0) {
                    cy = hit; int a0 = cy, b0 = cy;
                    while (a0 > 0 && inkAt((a0 - 1) * W + cx)) a0--;
                    while (b0 < H - 1 && inkAt((b0 + 1) * W + cx)) b0++;
                    if (b0 - a0 + 1 <= std::max(thick + 2.0, 0.4 * th)) r++;   // thin like a rule, not a letter's stem
                }
            }
            run += r; tot += nn;
            one = one || (nn >= 3 * th && r >= 0.9 * nn);   // a frame's edge runs on to one side only
        }
        if ((tot > 0 && run >= 0.7 * tot) || one) continue;
        todo.push_back({s, ruled});
    }
    pen.assign(N, 0); prt.assign(N, 0); lines.assign(N, 0); und.assign(N, 0); gap.assign(N, 0); rest.assign(N, 0);
    hang.assign(N, 0); paint.assign(N, 0);
    std::vector<cv::Vec4d> peers, shy; std::mutex mu;
    Page P{W, H, th, &ink, &segB, &printMask, &ls, &glyphs, &rSum, wbank, &pen, &prt, &lines, &und, &gap, &rest, &paint, nullptr, &peers, &mu, &shy};
    // the lines are judged apart and their results only OR-ed in: run them across the cores; those that
    // failed only for showing too little are judged again beside the strikes accepted on their printed line
    std::vector<uchar> softs(todo.size(), 0);
    cv::parallel_for_(cv::Range(0, (int)todo.size()), [&](const cv::Range &rg) {
        for (int t = rg.start; t < rg.end; t++) {
            const int s = todo[t].s;
            if (Judge(P, s, sst.at<int>(s, 0), sst.at<int>(s, 1), sst.at<int>(s, 2), sst.at<int>(s, 3), todo[t].ruled) == 2) softs[t] = 1;
        }
    });
    // a strike on a line of printed text (words written along a baseline), not on a lone word in a box, a
    // table or a picture: print letters standing on its baseline either side of it
    const double tolB = std::max(2.0, 0.12 * th);
    auto textLines = [&](const std::vector<cv::Vec4d> &all) {
        std::vector<cv::Vec4d> out;
        for (const auto &pr : all) {
            double wide = 0;
            for (int k = 1; k < nc && wide < kRowWidth * th; k++) {
                const int x = st.at<int>(k, 0), y = st.at<int>(k, 1), bw = st.at<int>(k, 2), bh = st.at<int>(k, 3);
                if (bh < 0.5 * th || bh > 2.0 * th || std::abs(y + bh - 1 - pr[1]) > tolB) continue;
                if (x + bw < pr[2] - kRow * th || x > pr[3] + kRow * th) continue;
                int n = 0, pc = 0;
                for (int yy = y; yy < y + bh; yy++) for (int xx = x; xx < x + bw; xx++)
                    if (lab.at<int>(yy, xx) == k) { n++; pc += printMask[yy * W + xx] ? 1 : 0; }
                if (pc < 0.3 * n) continue;
                wide += bw;
            }
            if (wide >= kRowWidth * th) out.push_back(pr);
        }
        return out;
    };
    // a line of bold print (a heading, a word list): the bank holds the body font only, so its tailed letters cannot
    // be told from a flick; the ink below such a line is left alone
    auto bold = [&](double base) {
        std::vector<double> ws;
        for (int k = 1; k < nc; k++) {
            const int x = st.at<int>(k, 0), y = st.at<int>(k, 1), bw = st.at<int>(k, 2), bh = st.at<int>(k, 3);
            if (bh < 0.6 * th || bh > 1.15 * th || bw > 1.5 * th || std::abs(y + bh - 1 - base) > tolB) continue;
            if (!printMask[(y + bh - 1) * W + x + bw / 2] && !printMask[y * W + x + bw / 2]) continue;
            cv::Mat m = (lab(cv::Rect(x, y, bw, bh)) == k) / 255; ws.push_back(AreaWidth(m));
        }
        return !ws.empty() && Median(ws) > 1.3 * wbank;
    };
    // the line rules hold on a line of body text: not on bold print, whose crossbars and joins run level too
    auto bodyLines = [&](const std::vector<cv::Vec4d> &all) {
        std::vector<cv::Vec4d> out; for (const auto &q : textLines(all)) if (!bold(q[1])) out.push_back(q); return out; };
    // lines that passed all but showing in open paper (a faint scan shows a strike little beside its letters):
    // three or more of them at one height over one printed line vouch for each other
    {
        std::vector<cv::Vec4d> sh = shy;
        std::sort(sh.begin(), sh.end(), [](const cv::Vec4d &a, const cv::Vec4d &b) {
            return a[1] != b[1] ? a[1] < b[1] : a[0] != b[0] ? a[0] < b[0] : a[2] < b[2]; });
        for (const auto &a : sh) {
            int g = 0; for (const auto &b : sh) g += std::abs(b[1] - a[1]) <= tolB && std::abs(b[0] - a[0]) <= kPeer * th;
            bool have = false;
            for (const auto &q : peers) have |= std::abs(q[1] - a[1]) <= tolB && std::abs(q[0] - a[0]) <= kPeer * th && q[2] == a[2];
            if (g >= 3 && !have && !bodyLines({a}).empty()) peers.push_back(a);
        }
    }
    const std::vector<cv::Vec4d> near = bodyLines(peers);
    if (!near.empty()) {
        P.near = &near;
        cv::parallel_for_(cv::Range(0, (int)todo.size()), [&](const cv::Range &rg) {
            for (int t = rg.start; t < rg.end; t++) {
                if (!softs[t]) continue;
                const int s = todo[t].s;
                // ...those near an accepted strike's height only
                const double cy = sst.at<int>(s, 1) + sst.at<int>(s, 3) / 2.0;
                bool close = false; for (const auto &q : near) close |= std::abs(cy - q[0]) <= th;
                if (!close) continue;
                Judge(P, s, sst.at<int>(s, 0), sst.at<int>(s, 1), sst.at<int>(s, 2), sst.at<int>(s, 3), todo[t].ruled);
            }
        });
    }
    // short straight runs at an accepted strike's height on its printed line (a faint scan breaks a strike over
    // "a" or "/-music" below the first pass's length; a wavy one bends past the arc test), judged beside those
    // strikes (not the lines judged already; those the first look set aside are cut up here)
    // (on a line struck through word after word: three strikes or more on its baseline, near them)
    std::vector<cv::Vec4d> near2;
    for (const auto &a : bodyLines(peers)) {
        int c = 0; for (const auto &q : peers) c += std::abs(q[1] - a[1]) <= tolB && std::abs(q[0] - a[0]) <= kPeer * th;
        if (c >= 3) near2.push_back(a);
    }
    if (!near2.empty()) {
        const int L2 = std::max(5, (int)RoundHalfUp(1.0 * th));
        cv::Mat seg2 = cv::Mat::zeros(H, W, CV_8U);
        for (double a = -12.0; a <= 12.0; a += 2.0) {
            cv::Mat k = cv::Mat::zeros(L2 + 2, L2 + 2, CV_8U), o; const double c = (L2 + 1) / 2.0, t = std::tan(a * CV_PI / 180);
            for (int x = 0; x < L2; x++) k.at<uchar>((int)RoundHalfUp(c + (x - c) * t), x) = 1;
            cv::morphologyEx(inkM, o, cv::MORPH_OPEN, k); seg2 |= o;
        }
        std::vector<uchar> band(N, 0), judged(ns, 0);
        for (const auto &pr : near2) {
            const int r0 = std::max(0, (int)(pr[0] - 0.5 * th)), r1 = std::min(H, (int)(pr[0] + 0.5 * th) + 1);
            double lo = pr[2], hi = pr[3];
            for (const auto &q : near2) if (std::abs(q[1] - pr[1]) <= tolB && std::abs(q[0] - pr[0]) <= kPeer * th) { lo = std::min(lo, q[2]); hi = std::max(hi, q[3]); }
            const int c0 = std::max(0, (int)(lo - 4.0 * th)), c1 = std::min(W, (int)(hi + 8.0 * th));
            for (int r = r0; r < r1; r++) for (int c = c0; c < c1; c++) band[r * W + c] = 1;
        }
        for (const auto &t : todo) judged[t.s] = 1;
        for (int i = 0; i < N; i++) if (!band[i] || judged[ls[i]]) seg2.data[i] = 0;
        cv::Mat l2, st2, ce2;
        const int n2 = cv::connectedComponentsWithStats(seg2, l2, st2, ce2, 8, CV_32S);
        std::vector<int> ls2(l2.begin<int>(), l2.end<int>());
        std::vector<uchar> segB2(N);
        for (int i = 0; i < N; i++) segB2[i] = judged[ls[i]] || seg2.data[i];
        std::vector<int> shortOnes;
        for (int s2 = 1; s2 < n2; s2++) {
            const int x = st2.at<int>(s2, 0), y = st2.at<int>(s2, 1), w = st2.at<int>(s2, 2), h = st2.at<int>(s2, 3);
            if (w > 12 * th || std::max(w, h) < L2) continue;
            int n = 0, taken = 0, onRule = 0;
            for (int yy = y; yy < y + h; yy++) for (int xx = x; xx < x + w; xx++) {
                const int i = yy * W + xx; if (ls2[i] != s2) continue;
                n++; taken += pen[i] || lines[i]; onRule += rl[i] != 0;
            }
            if (taken * 2 < n && onRule * 2 < n) shortOnes.push_back(s2);
        }
        Page P2 = P; P2.segB = &segB2; P2.ls = &ls2; P2.near = &near2;
        cv::parallel_for_(cv::Range(0, (int)shortOnes.size()), [&](const cv::Range &rg) {
            for (int t = rg.start; t < rg.end; t++) {
                const int s2 = shortOnes[t];
                Judge(P2, s2, st2.at<int>(s2, 0), st2.at<int>(s2, 1), st2.at<int>(s2, 2), st2.at<int>(s2, 3), false, true);
            }
        });
    }
    // the small letters' top on a baseline: the median top of the print pieces as tall as an "o" standing on it
    auto xTop = [&](double base, double &out) {
        std::vector<double> tops;
        for (int k = 1; k < nc; k++) {
            const int x = st.at<int>(k, 0), y = st.at<int>(k, 1), bw = st.at<int>(k, 2), bh = st.at<int>(k, 3);
            if (bh < 0.6 * th || bh > 1.15 * th || bw > 1.5 * th || std::abs(y + bh - 1 - base) > tolB) continue;
            if (!printMask[(y + bh - 1) * W + x + bw / 2] && !printMask[y * W + x + bw / 2]) continue;
            tops.push_back(y);
        }
        if (tops.size() < 3) return false;
        out = Median(tops); return true;
    };
    const std::vector<cv::Vec4d> rowsH = bodyLines(peers);
    Hanging(rowsH, th, W, H, ink, rl, printMask, tails, wbank, xTop, pen, hang);
    return true;
}

// `printMask`: print as the mask file has it (both print layers), off the pen; same size as `src`
// Returns the strikes found (their pen, at the page's size) for the mask file's strike layer, so the eraser
// does not take a level strike for a printed rule to re-join; empty when none.
inline cv::Mat Apply(const cv::Mat &src, cv::Mat &handwriting, cv::Mat &print, cv::Mat &overlap, const cv::Mat &printMask) {
    const int W = src.cols, H = src.rows, N = W * H;
    std::vector<uchar> pm(N);
    for (int y = 0; y < H; y++) { const uchar *p = printMask.ptr<uchar>(y); for (int x = 0; x < W; x++) pm[y * W + x] = p[x] ? 1 : 0; }
    std::vector<uchar> pen, cov, lines, und, gap, rest, hang, paint;
    if (!Explain(src, pm, pen, cov, lines, und, gap, rest, hang, paint)) return cv::Mat();
    // ink hanging below a struck line: pen with its soft rim (a grey scan's fringe the print layer took), not into
    // a fitted letter (the one it hangs from)
    std::vector<uchar> hg(N, 0);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const int i = y * W + x; bool on = hang[i];
        if (!on && !cov[i]) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            const int yy = y + dy, xx = x + dx;
            if (yy >= 0 && yy < H && xx >= 0 && xx < W && hang[yy * W + xx]) on = true;
        }
        hg[i] = on;
    }
    // pen in; print beside an accepted line back to print (not where the pen crosses it)
    cv::Mat add(H, W, CV_8U, pen.data()), lm(H, W, CV_8U, lines.data()), near, lD;
    cv::dilate(add, near, cv::Mat::ones(7, 7, CV_8U)); cv::dilate(lm, lD, cv::Mat::ones(3, 3, CV_8U));
    for (int y = 0; y < H; y++) {
        uchar *hp = handwriting.ptr<uchar>(y), *pp = print.ptr<uchar>(y), *op = overlap.ptr<uchar>(y);
        const uchar *np = near.ptr<uchar>(y), *dp = lD.ptr<uchar>(y);
        for (int x = 0; x < W; x++) {
            const int i = y * W + x;
            // a letter only its line's baseline shows as print: on the line, print under the pen (redrawn)
            if (paint[i]) { hp[x] = 255; op[x] = 255; }
            // no letter explains it: pen alone, not pen over print for the eraser to redraw
            else if (pen[i]) { hp[x] = 255; op[x] = 0; }
            // the letter's strokes the pen runs along: print under the pen, redrawn at the print's weight
            else if (und[i] && hp[x]) op[x] = 255;
            else if (gap[i]) op[x] = 0;
            // (...and off it, back whatever pen the other lines took there)
            if ((rest[i] || (cov[i] && np[x] && !pen[i] && !dp[x])) && hp[x]) { hp[x] = 0; pp[x] = 255; op[x] = 0; }
            if (hg[i]) { hp[x] = 255; pp[x] = 0; op[x] = 0; }
        }
    }
    if (cv::countNonZero(add) == 0) return cv::Mat();
    return add > 0;
}

}  // namespace strikeexplain
