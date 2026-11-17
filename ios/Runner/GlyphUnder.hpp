// GlyphUnder: mirror GlyphUnder.kt on Android.
// The part of a printed letter under the pen (an "o"'s bottom under a stroke touching it, an "r"'s arm along a
// strike): the page's own clean letters (wholly print, printed three times or more) are matched on each print
// piece the pen touches, judged off the pen (the letter holds the piece 90% within 1 px; fits the ink off the
// pen 85% exact, 97% within 1 px; 10% of hull ink outside it at most; 60% of it off the pen). The best fit's
// pixels under the pen are print only where every letter fitting within 2 px as well holds them too (give or
// take a pixel: an "e" and an "o" a strike runs through differ only under it, so nothing is guessed). Those
// pixels become print under the pen (overlap: redrawn after the erase). Returns them, or an empty Mat.
#pragma once

#import <opencv2/opencv.hpp>
#import "FastCorr.hpp"
#import <algorithm>
#import <cmath>
#import <vector>

namespace glyphunder {

struct Glyph {
    int w, h; cv::Mat t, r; double rSum, n; std::vector<uchar> bits, near;   // near: grown 1 px, (w+2)x(h+2)
};

inline std::vector<float> Shape(const cv::Mat &m) {
    cv::Mat f, r; m.convertTo(f, CV_32F); cv::resize(f, r, cv::Size(16, 16), 0, 0, cv::INTER_AREA);
    std::vector<float> v(r.begin<float>(), r.end<float>());
    double s = 0; for (float x : v) s += x * x;
    const float n = (float)(std::sqrt(s) + 1e-6); for (float &x : v) x /= n;
    return v;
}

inline float Dot(const std::vector<float> &a, const std::vector<float> &b) { float s = 0; for (size_t i = 0; i < a.size(); i++) s += a[i] * b[i]; return s; }

inline std::vector<float> Match(const cv::Mat &img, const cv::Mat &t) {
    cv::Mat r; fastcorr::CCorr(img, t, r);
    return std::vector<float>(r.begin<float>(), r.end<float>());
}

// handwriting / print / overlap CV_8UC1 (nonzero = set); overlap updated in place; src BGR
inline cv::Mat Apply(const cv::Mat &src, const cv::Mat &handwriting, const cv::Mat &print, cv::Mat &overlap) {
    const double kExact = 0.85, kHit = 0.97, kExtra = 0.1, kMinVis = 0.6, kLowVis = 0.45, kSure = 0.95, kRate = 0.08; const int kErrSlack = 2;
    const int W = src.cols, H = src.rows, N = W * H;
    cv::Mat inkM;
    {
        cv::Mat g, bg; cv::cvtColor(src, g, cv::COLOR_BGR2GRAY);
        cv::morphologyEx(g, bg, cv::MORPH_CLOSE, cv::Mat::ones(25, 25, CV_8U));
        cv::subtract(bg, g, g); cv::threshold(g, inkM, 60, 1, cv::THRESH_BINARY);
    }
    std::vector<uchar> ink(N), hw(N), pure(N);
    for (int y = 0; y < H; y++) {
        const uchar *ip = inkM.ptr<uchar>(y), *hp = handwriting.ptr<uchar>(y), *pp = print.ptr<uchar>(y);
        for (int x = 0; x < W; x++) { const int i = y * W + x; ink[i] = ip[x] != 0; hw[i] = hp[x] != 0; pure[i] = pp[x] && !hp[x] && ip[x]; }
    }
    // text height: the median ink piece
    cv::Mat lab, st, ce;
    const int nc = cv::connectedComponentsWithStats(inkM, lab, st, ce, 8, CV_32S);
    std::vector<int> hs;
    for (int k = 1; k < nc; k++) if (st.at<int>(k, cv::CC_STAT_AREA) >= 15 && st.at<int>(k, cv::CC_STAT_HEIGHT) < H / 20.0) hs.push_back(st.at<int>(k, cv::CC_STAT_HEIGHT));
    if (hs.empty()) return cv::Mat();
    std::sort(hs.begin(), hs.end());
    const int th = hs[hs.size() / 2];
    // the bank: letter-sized ink pieces wholly print that the page prints three times or more
    struct Cand { int w, h; std::vector<float> v; cv::Mat m; };
    std::vector<Cand> cand;
    for (int k = 1; k < nc; k++) {
        const int x = st.at<int>(k, 0), y = st.at<int>(k, 1), bw = st.at<int>(k, 2), bh = st.at<int>(k, 3), a = st.at<int>(k, 4);
        if (a < 12 || bh < 0.4 * th || bh > 1.7 * th || bw > 2.2 * th) continue;
        int cnt = 0, pc = 0;
        cv::Mat m(bh, bw, CV_8U, cv::Scalar(0));
        for (int yy = y; yy < y + bh; yy++) for (int xx = x; xx < x + bw; xx++) {
            if (lab.at<int>(yy, xx) != k) continue;
            cnt++; pc += pure[yy * W + xx]; m.at<uchar>(yy - y, xx - x) = 1;
        }
        if (pc < 0.98 * cnt) continue;
        cand.push_back({bw, bh, Shape(m), m});
    }
    std::vector<int> bank;
    for (size_t i = 0; i < cand.size(); i++) {
        const Cand &c = cand[i]; int tw = 0;
        for (size_t j = 0; j < cand.size(); j++) if (j != i && std::abs(cand[j].w - c.w) <= 1 && std::abs(cand[j].h - c.h) <= 1 && Dot(cand[j].v, c.v) > 0.93f) tw++;
        bool dup = false;
        for (int b : bank) if (std::abs(cand[b].w - c.w) <= 1 && std::abs(cand[b].h - c.h) <= 1 && Dot(cand[b].v, c.v) > 0.97f) { dup = true; break; }
        if (tw >= 2 && !dup) bank.push_back((int)i);
    }
    std::vector<Glyph> glyphs;
    for (int bi : bank) {
        const Cand &c = cand[bi];
        Glyph g; g.w = c.w; g.h = c.h; c.m.convertTo(g.t, CV_32F);
        std::vector<std::vector<cv::Point>> cs; cv::findContours(c.m.clone(), cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        std::vector<cv::Point> pts; for (auto &v : cs) pts.insert(pts.end(), v.begin(), v.end());
        std::vector<cv::Point> hp; cv::convexHull(pts, hp);
        cv::Mat hull(c.h, c.w, CV_8U, cv::Scalar(0)); cv::fillPoly(hull, std::vector<std::vector<cv::Point>>{hp}, cv::Scalar(1));
        cv::Mat rr = hull - c.m; rr.convertTo(g.r, CV_32F);
        g.rSum = std::max(1.0, cv::sum(g.r)[0]); g.n = cv::sum(g.t)[0];
        g.bits.assign(c.m.begin<uchar>(), c.m.end<uchar>());
        g.near.assign((g.w + 2) * (g.h + 2), 0);
        for (int r = 0; r < g.h; r++) for (int cc = 0; cc < g.w; cc++) if (g.bits[r * g.w + cc])
            for (int dr = 0; dr <= 2; dr++) for (int dc = 0; dc <= 2; dc++) g.near[(r + dr) * (g.w + 2) + cc + dc] = 1;
        glyphs.push_back(g);
    }
    if (glyphs.empty()) return cv::Mat();
    // the pen and 1 px round it: what is judged off the pen
    cv::Mat penD; cv::dilate(handwriting, penD, cv::Mat::ones(3, 3, CV_8U));
    cv::Mat pm(H, W, CV_8U); for (int i = 0; i < N; i++) pm.data[i] = pure[i];
    cv::Mat pl, pst, pce;
    const int np = cv::connectedComponentsWithStats(pm, pl, pst, pce, 8, CV_32S);
    std::vector<int> todo;
    for (int k = 1; k < np; k++) {
        const int x = pst.at<int>(k, 0), y = pst.at<int>(k, 1), w = pst.at<int>(k, 2), h = pst.at<int>(k, 3), a = pst.at<int>(k, 4);
        if (a < 6 || h > 1.8 * th || w > 3 * th) continue;
        bool touch = false;
        for (int yy = y; yy < y + h && !touch; yy++) for (int xx = x; xx < x + w; xx++) if (pl.at<int>(yy, xx) == k && penD.at<uchar>(yy, xx)) { touch = true; break; }
        if (touch) todo.push_back(k);
    }
    // the pieces are judged apart, each giving only its own letter's pixels: across the cores
    std::vector<std::vector<int>> found(todo.size());
    cv::parallel_for_(cv::Range(0, (int)todo.size()), [&](const cv::Range &rg) {
    for (int t = rg.start; t < rg.end; t++) {
        const int k = todo[t];
        const int x = pst.at<int>(k, 0), y = pst.at<int>(k, 1), w = pst.at<int>(k, 2), h = pst.at<int>(k, 3);
        // a piece the pen cut off its letter (an "m"'s leg under a strike along its top): room for the whole letter
        const int p = (int)(0.4 * th) + 2, px = th + 2;
        const int x0 = std::max(0, x - px), y0 = std::max(0, y - p), x1 = std::min(W, x + w + px), y1 = std::min(H, y + h + p);
        const int ww = x1 - x0, wh = y1 - y0, wn = ww * wh;
        std::vector<uchar> ib(wn), off(wn), piece(wn);
        int pn = 0;
        cv::Mat cM(wh, ww, CV_32F), ieM(wh, ww, CV_32F), iM(wh, ww, CV_32F);
        for (int r = 0; r < wh; r++) for (int c = 0; c < ww; c++) {
            const int i = (y0 + r) * W + x0 + c, j = r * ww + c;
            ib[j] = ink[i]; off[j] = !penD.data[i]; piece[j] = pl.at<int>(y0 + r, x0 + c) == k; pn += piece[j];
            cM.at<float>(r, c) = off[j] ? 1.f : 0.f; ieM.at<float>(r, c) = off[j] && ib[j] ? 1.f : 0.f; iM.at<float>(r, c) = ib[j] ? 1.f : 0.f;
        }
        cv::Mat idM; cv::dilate(iM, idM, cv::Mat::ones(3, 3, CV_8U)); idM = idM.mul(cM);
        struct HitG { int err, x, y, g; };
        std::vector<HitG> hits;
        for (size_t gi = 0; gi < glyphs.size(); gi++) {
            const Glyph &g = glyphs[gi];
            // the letter holds the piece and shows 60% or more beside the pen (the piece, mostly)
            if (g.h > wh || g.w > ww || g.h < h - 2 || g.w < w - 2 || g.n < 0.8 * pn || g.n > 6 * pn) continue;
            const int rc = ww - g.w + 1;
            const std::vector<float> den = Match(cM, g.t), ex = Match(ieM, g.t);
            bool anyOk = false;
            // (less of it beside the pen when what shows fits all but exactly: a strike along an "m"'s arches)
            auto vis = [&](size_t i, double d) { return den[i] >= kMinVis * g.n || (den[i] >= kLowVis * g.n && ex[i] / d >= kSure); };
            for (size_t i = 0; i < den.size() && !anyOk; i++) anyOk = vis(i, std::max((double)den[i], 1.0)) && ex[i] / std::max((double)den[i], 1.0) >= kExact;
            if (!anyOk) continue;
            const std::vector<float> hd = Match(idM, g.t), xt = Match(ieM, g.r);
            for (size_t i = 0; i < den.size(); i++) {
                const double d = std::max((double)den[i], 1.0);
                if (!vis(i, d) || ex[i] / d < kExact || hd[i] / d < kHit || xt[i] / g.rSum > kExtra) continue;
                const int gx = (int)i % rc, gy = (int)i / rc;
                // the letter holds the piece (within 1 px); its error: off the pen and within 1 px of it,
                // letter ink the image lacks and image ink the letter lacks
                int held = 0, err = 0;
                for (int r = -1; r <= g.h; r++) for (int c = -1; c <= g.w; c++) {
                    const int wr = gy + r, wc = gx + c;
                    if (wr < 0 || wr >= wh || wc < 0 || wc >= ww || !g.near[(r + 1) * (g.w + 2) + c + 1]) continue;
                    const int j = wr * ww + wc;
                    const bool inG = r >= 0 && r < g.h && c >= 0 && c < g.w && g.bits[r * g.w + c];
                    held += piece[j];
                    if (off[j] && inG != (bool)ib[j]) err++;
                }
                if (held < 0.9 * pn) continue;
                hits.push_back({err, gx, gy, (int)gi});
            }
        }
        if (hits.empty()) continue;
        int me = hits[0].err; for (const HitG &hh : hits) me = std::min(me, hh.err);
        // (a bigger letter misses more pixels by the count: as well is within 2 px, or as few per its size)
        std::vector<HitG> close; for (const HitG &hh : hits) if (hh.err <= me + kErrSlack || hh.err <= kRate * glyphs[hh.g].n) close.push_back(hh);
        // a bigger letter fitting as well goes before the closest only for ink beside the pen it holds and that
        // one lacks (an "m"'s other legs over the "l" one leg fits; a "t"'s crossbar along a strike over an "l"
        // is no such ink); of those, the biggest and the ones its size. Close fits still agree only where all
        // hold ink (an "e" and an "o" a strike runs through)
        HitG b1 = hits[0]; for (const HitG &hh : hits) if (hh.err < b1.err) b1 = hh;
        auto extra = [&](const HitG &b, const HitG &a) {
            const Glyph &gb = glyphs[b.g], &ga = glyphs[a.g]; int n = 0;
            for (int r = 0; r < gb.h; r++) for (int c = 0; c < gb.w; c++) {
                if (!gb.bits[r * gb.w + c]) continue;
                const int wr = b.y + r, wc = b.x + c, j = wr * ww + wc;
                if (!ib[j] || !off[j]) continue;
                const int ar = wr - a.y + 1, ac = wc - a.x + 1;
                if (ar >= 0 && ar < ga.h + 2 && ac >= 0 && ac < ga.w + 2 && ga.near[ar * (ga.w + 2) + ac]) continue;
                n++;
            }
            return n;
        };
        std::vector<HitG> wider, best;
        for (const HitG &hh : close) if (glyphs[hh.g].n >= 1.15 * glyphs[b1.g].n && extra(hh, b1) >= 2) wider.push_back(hh);
        if (wider.empty()) { for (const HitG &hh : close) if (hh.err <= me + kErrSlack) best.push_back(hh); }
        else {
            double big = 0; for (const HitG &hh : wider) big = std::max(big, glyphs[hh.g].n);
            for (const HitG &hh : wider) if (glyphs[hh.g].n >= 0.85 * big) best.push_back(hh);
        }
        // the best fit's pixels that every other close fit holds too, give or take a pixel
        HitG b0 = best[0]; for (const HitG &hh : best) if (hh.err < b0.err) b0 = hh;
        const Glyph &g0 = glyphs[b0.g];
        for (int r = 0; r < g0.h; r++) for (int c = 0; c < g0.w; c++) {
            if (!g0.bits[r * g0.w + c]) continue;
            const int wr = b0.y + r, wc = b0.x + c, j = wr * ww + wc, i = (y0 + wr) * W + x0 + wc;
            if (!ib[j] || !hw[i]) continue;
            bool all = true;
            for (const HitG &b : best) {
                const Glyph &g = glyphs[b.g]; const int nr = wr - b.y + 1, nc2 = wc - b.x + 1;
                if (nr < 0 || nr >= g.h + 2 || nc2 < 0 || nc2 >= g.w + 2 || !g.near[nr * (g.w + 2) + nc2]) { all = false; break; }
            }
            if (all) found[t].push_back(i);
        }
    }
    });
    std::vector<uchar> out(N, 0);
    int px = 0;
    for (const auto &f : found) for (int i : f) if (!out[i]) { out[i] = 1; px++; }
    if (px == 0) return cv::Mat();
    cv::Mat res(H, W, CV_8U);
    for (int i = 0; i < N; i++) { res.data[i] = out[i] ? 255 : 0; if (out[i]) overlap.data[i] = 255; }
    return res;
}

}  // namespace glyphunder
