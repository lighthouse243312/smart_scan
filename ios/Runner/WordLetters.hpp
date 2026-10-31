// WordLetters: mirror WordLetters.kt on Android.
// Printed letters inside a printed word that the steps before took as handwriting, with no pen mark
// needed beside them: a run of dark neutral letter-sized pieces, each mostly handwriting, a twin of
// the page's printed font (> 0.92) and level with the text line (ascenders 0.45 text heights), with
// print right before and right after the run (within 1.2 text heights) outweighing 3 to 1 the other
// handwriting there. The pen around the run keeps its rim (1 px). Runs last, after StrikeExplain.
#pragma once

#import <opencv2/opencv.hpp>
#import <algorithm>
#import <cmath>
#import <vector>
#import "FontVote.hpp"

namespace wordletters {

// handwriting / print / overlap CV_8UC1 (nonzero = set), updated in place; src BGR.
inline void Apply(const cv::Mat &src, cv::Mat &handwriting, cv::Mat &print, cv::Mat &overlap) {
    const float TWIN = 0.92f; const double UP = 0.45, RATIO = 3.0;
    const int w = src.cols, h = src.rows;
    // dark ink and its colour, as FontVote measures them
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
    cv::Mat rules, hR, vR;
    const int len = std::max(30, std::max(w, h) / 40);
    cv::morphologyEx(ink, hR, cv::MORPH_OPEN, cv::Mat::ones(1, len, CV_8U));
    cv::morphologyEx(ink, vR, cv::MORPH_OPEN, cv::Mat::ones(len, 1, CV_8U));
    cv::bitwise_or(hR, vR, rules); cv::dilate(rules, rules, cv::Mat::ones(3, 3, CV_8U));
    const cv::Mat pure = (print != 0) & (handwriting == 0) & (ink != 0);
    const fontvote::FontProfile font = fontvote::FontProfile::Of(pure & (rules == 0));
    const double th = font.textH;
    // handwriting pieces bigger than a letter (loops, ticks, lines)
    cv::Mat marks(h, w, CV_8U);
    {
        cv::Mat lb, st, ce;
        const int k = cv::connectedComponentsWithStats(handwriting != 0, lb, st, ce, 8, CV_32S);
        std::vector<uchar> big(k, 0);
        for (int l = 1; l < k; l++) big[l] = std::max(st.at<int>(l, cv::CC_STAT_WIDTH), st.at<int>(l, cv::CC_STAT_HEIGHT)) > 2.5 * th;
        for (int y = 0; y < h; y++) { const int *a = lb.ptr<int>(y); uchar *m = marks.ptr<uchar>(y); for (int x = 0; x < w; x++) m[x] = big[a[x]]; }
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
    auto S = [&](int l, int f) { return st.at<int>(l, f); };
    // candidates: letter-sized handwriting pieces shaped and placed like the page's printed letters
    std::vector<int> cand;
    for (int l = 1; l < k; l++) {
        const int x = S(l, cv::CC_STAT_LEFT), y = S(l, cv::CC_STAT_TOP), bw = S(l, cv::CC_STAT_WIDTH), bh = S(l, cv::CC_STAT_HEIGHT);
        if (S(l, cv::CC_STAT_AREA) < 12 || hwc[l] * 2 <= cnt[l] || bh > 1.6 * th || bw > 2.5 * th || bh < 0.35 * th) continue;
        const cv::Rect r(x, y, bw, bh);
        if (font.TwinScore(lb(r) == l) > TWIN && font.InTextLine(r, UP)) cand.push_back(l);
    }
    std::vector<uchar> isCand(k, 0); for (int l : cand) isCand[l] = 1;
    // the pen's rim: 1 px round any non-candidate handwriting
    cv::Mat rim(h, w, CV_8U);
    for (int y = 0; y < h; y++) {
        const int *a = lb.ptr<int>(y); const uchar *hw = handwriting.ptr<uchar>(y), *in = ink.ptr<uchar>(y); uchar *m = rim.ptr<uchar>(y);
        for (int x = 0; x < w; x++) m[x] = hw[x] && in[x] && !isCand[a[x]];
    }
    cv::dilate(rim, rim, cv::Mat::ones(3, 3, CV_8U));
    // runs of candidates along the line, gaps under 0.6 text heights
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return S(a, cv::CC_STAT_LEFT) < S(b, cv::CC_STAT_LEFT); });
    std::vector<uchar> used(k, 0);
    for (int c : cand) {
        if (used[c]) continue;
        std::vector<int> run{c}; used[c] = 1;
        const double cy = S(c, cv::CC_STAT_TOP) + S(c, cv::CC_STAT_HEIGHT) / 2.0;
        for (;;) {
            int x1 = 0; for (int j : run) x1 = std::max(x1, S(j, cv::CC_STAT_LEFT) + S(j, cv::CC_STAT_WIDTH));
            int next = -1;
            for (int j : cand) {
                if (used[j]) continue;
                const int gap = S(j, cv::CC_STAT_LEFT) - x1;
                if (gap >= 0 && gap < 0.6 * th && std::abs(S(j, cv::CC_STAT_TOP) + S(j, cv::CC_STAT_HEIGHT) / 2.0 - cy) < 0.5 * th) { next = j; break; }
            }
            if (next < 0) break;
            run.push_back(next); used[next] = 1;
        }
        int x0 = w, x1 = 0, y0 = h, y1 = 0;
        for (int j : run) {
            x0 = std::min(x0, S(j, cv::CC_STAT_LEFT)); x1 = std::max(x1, S(j, cv::CC_STAT_LEFT) + S(j, cv::CC_STAT_WIDTH));
            y0 = std::min(y0, S(j, cv::CC_STAT_TOP)); y1 = std::max(y1, S(j, cv::CC_STAT_TOP) + S(j, cv::CC_STAT_HEIGHT));
        }
        const int bx0 = std::max(0, x0 - (int)(1.2 * th)), bx1 = std::min(w, x1 + (int)(1.2 * th));
        int left = 0, right = 0, pen = 0;
        for (int yy = y0; yy < y1; yy++) {
            const int *a = lb.ptr<int>(yy); const uchar *pu = pure.ptr<uchar>(yy), *hw = handwriting.ptr<uchar>(yy), *in = ink.ptr<uchar>(yy), *mk = marks.ptr<uchar>(yy);
            for (int xx = bx0; xx < bx1; xx++) {
                if (xx < x0 && pu[xx]) left++;
                if (xx >= x1 && pu[xx]) right++;
                if (hw[xx] && in[xx] && !isCand[a[xx]] && !mk[xx]) pen++;
            }
        }
        const double need = 0.3 * th * th / 4;
        if (left <= need || right <= need || left + right <= RATIO * pen) continue;
        for (int l : run) {
            const int x = S(l, cv::CC_STAT_LEFT), y = S(l, cv::CC_STAT_TOP), bw = S(l, cv::CC_STAT_WIDTH), bh = S(l, cv::CC_STAT_HEIGHT);
            for (int yy = y; yy < y + bh; yy++) for (int xx = x; xx < x + bw; xx++)
                if (lb.at<int>(yy, xx) == l && !rim.at<uchar>(yy, xx)) {
                    handwriting.at<uchar>(yy, xx) = 0; print.at<uchar>(yy, xx) = 255; overlap.at<uchar>(yy, xx) = 0;
                }
        }
    }
}

}  // namespace wordletters
