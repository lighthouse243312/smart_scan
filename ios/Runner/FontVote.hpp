// FontProfile + FontVote: mirror FontProfile.kt / FontVote.kt on Android.
// Last say on dark, colourless ink against the page's own printed font: a printed letter circled or
// ticked by the pen is given back to print when its shape repeats among the page's printed letters,
// a pen mark bigger than a letter is right by it and its neighbours on the line are print. A straight
// thin stroke among print (the pen crossing the print) stays handwriting.
#pragma once

#import <opencv2/opencv.hpp>
#import <algorithm>
#import <cmath>
#import <vector>

namespace fontvote {

class FontProfile {
public:
    double textH = 20;

    static FontProfile Of(const cv::Mat &pure) {
        FontProfile f;
        cv::Mat lb, st, ce;
        const int k = cv::connectedComponentsWithStats(pure, lb, st, ce, 8, CV_32S);
        std::vector<int> hs;
        for (int l = 1; l < k; l++)
            if (st.at<int>(l, cv::CC_STAT_AREA) >= 20 && st.at<int>(l, cv::CC_STAT_HEIGHT) < pure.rows / 20)
                hs.push_back(st.at<int>(l, cv::CC_STAT_HEIGHT));
        std::sort(hs.begin(), hs.end());
        f.textH = hs.empty() ? 20.0 : hs[hs.size() / 2];
        for (int l = 1; l < k; l++) {
            const int x = st.at<int>(l, cv::CC_STAT_LEFT), y = st.at<int>(l, cv::CC_STAT_TOP);
            const int bw = st.at<int>(l, cv::CC_STAT_WIDTH), bh = st.at<int>(l, cv::CC_STAT_HEIGHT), a = st.at<int>(l, cv::CC_STAT_AREA);
            if (a < 8 || bh > 1.6 * f.textH) continue;
            f.letters.push_back(cv::Rect(x, y, bw, bh));
            if (a < 30 || bw < 3 || bh < 3 || f.bank.size() >= 4000) continue;
            cv::Mat own = lb(cv::Rect(x, y, bw, bh)) == l;
            f.bank.push_back({bw, bh, Shape(own)});
        }
        return f;
    }

    // Whether the piece r sits in the line of the printed letters beside it; its top may stand up text
    // heights above theirs (an ascender).
    bool InTextLine(const cv::Rect &r, double up = 0.35) const {
        if (r.height < 0.3 * textH && r.width > 0.8 * textH) return false;
        const double cx = r.x + r.width / 2.0, cy = r.y + r.height / 2.0;
        std::vector<int> tops, bots; int tallest = 0;
        for (const auto &b : letters) {
            const double dx = std::abs(b.x + b.width / 2.0 - cx);
            if (dx > 0 && dx < 3 * textH && std::abs(b.y + b.height / 2.0 - cy) < 0.6 * textH) {
                tops.push_back(b.y); bots.push_back(b.y + b.height); tallest = std::max(tallest, b.height);
            }
        }
        if (tops.size() < 2) return false;
        std::sort(tops.begin(), tops.end()); std::sort(bots.begin(), bots.end());
        const int top = tops[tops.size() / 2], bot = bots[bots.size() / 2];
        return r.y >= top - up * textH && r.y + r.height <= bot + 0.45 * textH && r.height <= 1.15 * tallest;
    }

    // How many printed letters of about the piece's size match its shape above min (stops at cap).
    int TwinCount(const cv::Mat &mask, float min, int cap) const {
        const int w = mask.cols, h = mask.rows;
        if (w < 3 || h < 3) return 0;
        const std::vector<float> v = Shape(mask); int c = 0;
        for (const auto &g : bank) {
            if (std::abs(g.h - h) > 0.15 * h + 1 || std::abs(g.w - w) > 0.2 * w + 1) continue;
            float dot = 0;
            for (size_t i = 0; i < v.size(); i++) dot += v[i] * g.v[i];
            if (dot > min && ++c >= cap) break;
        }
        return c;
    }

    // Best shape match (0..1) of the piece mask (its own box) among printed letters of about its size.
    float TwinScore(const cv::Mat &mask) const {
        const int w = mask.cols, h = mask.rows;
        if (w < 3 || h < 3) return 0;
        const std::vector<float> v = Shape(mask); float best = 0;
        for (const auto &g : bank) {
            if (std::abs(g.h - h) > 0.15 * h + 1 || std::abs(g.w - w) > 0.2 * w + 1) continue;
            float dot = 0;
            for (size_t i = 0; i < v.size(); i++) dot += v[i] * g.v[i];
            best = std::max(best, dot);
        }
        return best;
    }

private:
    struct Glyph { int w, h; std::vector<float> v; };
    std::vector<cv::Rect> letters;
    std::vector<Glyph> bank;

    static std::vector<float> Shape(const cv::Mat &mask) {
        cv::Mat f, s;
        mask.convertTo(f, CV_32F);
        cv::resize(f, s, cv::Size(16, 16), 0, 0, cv::INTER_AREA);
        std::vector<float> v(s.begin<float>(), s.end<float>());
        float n = 0; for (float x : v) n += x * x;
        n = std::sqrt(n) + 1e-6f;
        for (float &x : v) x /= n;
        return v;
    }
};

// handwriting / print / overlap CV_8UC1 (nonzero = set), updated in place; src BGR.
inline void Apply(const cv::Mat &src, cv::Mat &handwriting, cv::Mat &print, cv::Mat &overlap) {
    const int w = src.cols, h = src.rows;
    // dark ink and its colour
    cv::Mat gray, bg, ink;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::morphologyEx(gray, bg, cv::MORPH_CLOSE, cv::Mat::ones(25, 25, CV_8U));
    cv::threshold(bg - gray, ink, 40, 255, cv::THRESH_BINARY);
    cv::Mat lab, ch;
    cv::cvtColor(src, lab, cv::COLOR_BGR2Lab);
    ch.create(h, w, CV_32F);
    for (int y = 0; y < h; y++) {
        const cv::Vec3b *p = lab.ptr<cv::Vec3b>(y); float *c = ch.ptr<float>(y);
        for (int x = 0; x < w; x++) { const double a = p[x][1] - 128.0, b = p[x][2] - 128.0; c[x] = (float)std::sqrt(a * a + b * b); }
    }
    cv::blur(ch, ch, cv::Size(3, 3));
    // ruled lines (answer lines, boxes): not letters
    cv::Mat rules, hR, vR;
    const int len = std::max(30, std::max(w, h) / 40);
    cv::morphologyEx(ink, hR, cv::MORPH_OPEN, cv::Mat::ones(1, len, CV_8U));
    cv::morphologyEx(ink, vR, cv::MORPH_OPEN, cv::Mat::ones(len, 1, CV_8U));
    cv::bitwise_or(hR, vR, rules); cv::dilate(rules, rules, cv::Mat::ones(3, 3, CV_8U));
    const cv::Mat pure = (print != 0) & (handwriting == 0) & (ink != 0) & (rules == 0);
    const FontProfile font = FontProfile::Of(pure);
    const double th = font.textH;
    // pen marks bigger than a letter
    cv::Mat marks = cv::Mat::zeros(h, w, CV_8U);
    {
        cv::Mat lb, st, ce;
        const int k = cv::connectedComponentsWithStats(handwriting != 0, lb, st, ce, 8, CV_32S);
        std::vector<uchar> big(k, 0);
        for (int l = 1; l < k; l++) big[l] = std::max(st.at<int>(l, cv::CC_STAT_WIDTH), st.at<int>(l, cv::CC_STAT_HEIGHT)) > 2.5 * th;
        for (int y = 0; y < h; y++) { const int *a = lb.ptr<int>(y); uchar *m = marks.ptr<uchar>(y); for (int x = 0; x < w; x++) m[x] = big[a[x]]; }
        cv::dilate(marks, marks, cv::Mat::ones(5, 5, CV_8U));
    }
    // the pieces: dark neutral ink off the rules
    const cv::Mat pm = (ink != 0) & (ch < 8) & (rules == 0);
    cv::Mat lb, st, ce;
    const int k = cv::connectedComponentsWithStats(pm, lb, st, ce, 8, CV_32S);
    std::vector<int> cnt(k, 0), hwc(k, 0);
    for (int y = 0; y < h; y++) {
        const int *a = lb.ptr<int>(y); const uchar *hw = handwriting.ptr<uchar>(y);
        for (int x = 0; x < w; x++) if (a[x] > 0) { cnt[a[x]]++; if (hw[x]) hwc[a[x]]++; }
    }
    for (int l = 1; l < k; l++) {
        const int x = st.at<int>(l, cv::CC_STAT_LEFT), y = st.at<int>(l, cv::CC_STAT_TOP);
        const int bw = st.at<int>(l, cv::CC_STAT_WIDTH), bh = st.at<int>(l, cv::CC_STAT_HEIGHT), area = st.at<int>(l, cv::CC_STAT_AREA);
        if (area < 12 || hwc[l] * 2 <= cnt[l]) continue;
        if (std::max(bw, bh) > 5 * th || bh > 1.6 * th || bw > 2.5 * th) continue;
        // a pen mark bigger than a letter right by it; a piece on an answer line is a written word's tail
        bool near = false, onRule = false;
        for (int yy = std::max(0, y - 2); yy < std::min(h, y + bh + 2); yy++)
            for (int xx = std::max(0, x - 2); xx < std::min(w, x + bw + 2); xx++) {
                if (marks.at<uchar>(yy, xx) && lb.at<int>(yy, xx) != l) near = true;
                if (rules.at<uchar>(yy, xx)) onRule = true;
            }
        if (!near || onRule) continue;
        // neighbours on the line: print, not the letters of a handwritten word
        int pureN = 0, hwN = 0;
        const int bx0 = std::max(0, x - (int)(1.2 * th)), bx1 = std::min(w, x + bw + (int)(1.2 * th));
        for (int yy = y; yy < y + bh; yy++) for (int xx = bx0; xx < bx1; xx++) {
            if (xx >= x && xx < x + bw) continue;
            if (!ink.at<uchar>(yy, xx)) continue;
            if (pure.at<uchar>(yy, xx)) pureN++;
            else if (handwriting.at<uchar>(yy, xx) && (ch.at<float>(yy, xx) < 8 || !marks.at<uchar>(yy, xx))) hwN++;
        }
        if (pureN <= 1.5 * hwN) continue;
        // a straight thin stroke (the pen crossing print): its own case, stays handwriting
        double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0; int m = 0;
        for (int yy = y; yy < y + bh; yy++) for (int xx = x; xx < x + bw; xx++) if (lb.at<int>(yy, xx) == l) {
            sx += xx; sy += yy; sxx += (double)xx * xx; syy += (double)yy * yy; sxy += (double)xx * yy; m++;
        }
        const double cxx = sxx / m - (sx / m) * (sx / m), cyy = syy / m - (sy / m) * (sy / m), cxy = sxy / m - (sx / m) * (sy / m);
        const double tr = cxx + cyy, det = cxx * cyy - cxy * cxy, disc = std::sqrt(std::max(0.0, tr * tr / 4 - det));
        const double e1 = tr / 2 + disc, e0 = std::max(1e-6, tr / 2 - disc);
        const bool straight = std::sqrt(e1 / e0) >= 3.0;
        // the font's twin; a straight piece ("/", "l", "(") only when the page prints that very shape
        // again and again and it stands in the text line — a pen stroke repeats no glyph
        const cv::Rect r(x, y, bw, bh);
        const cv::Mat own = lb(r) == l;
        bool ok;
        if (straight) ok = font.TwinCount(own, 0.95f, 3) >= 3 && font.InTextLine(r);
        else { const float c = font.TwinScore(own); ok = c > 0.95f || (c > 0.85f && font.InTextLine(r)); }
        if (!ok) continue;
        for (int yy = y; yy < y + bh; yy++) for (int xx = x; xx < x + bw; xx++) if (lb.at<int>(yy, xx) == l) {
            handwriting.at<uchar>(yy, xx) = 0; print.at<uchar>(yy, xx) = 255; overlap.at<uchar>(yy, xx) = 0;
        }
    }
}

}  // namespace fontvote
