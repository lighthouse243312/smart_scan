// Cross-correlation (cv::matchTemplate TM_CCORR) for the small templates the glyph matchers use —
// a letter against a strip or a window a few letters wide.
//
// cv::matchTemplate on float images correlates through a DFT in double precision (crossCorr
// promotes any depth above 8-bit to CV_64F): for a letter-sized template that is far more work than
// the correlation itself, and it was the bulk of the erase's matching time on the phone. Here the
// sum is taken directly, one template tap at a time over a whole result row (a contiguous
// multiply-add the compiler vectorises), skipping zero taps (the templates are mostly glyph masks).
// With 0/1 images and templates every sum is an exact integer; otherwise it differs from the
// DFT's by float rounding only. Large correlations (where the DFT wins) still go to matchTemplate.
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace fastcorr {

/// result(y, x) = sum over (i, j) of img(y + i, x + j) * t(i, j); both CV_32FC1, result CV_32FC1
/// of size (img - t + 1), as cv::matchTemplate(img, t, result, cv::TM_CCORR).
inline void CCorr(const cv::Mat &img, const cv::Mat &t, cv::Mat &result) {
    CV_Assert(img.type() == CV_32FC1 && t.type() == CV_32FC1 && t.rows <= img.rows && t.cols <= img.cols);
    const int rr = img.rows - t.rows + 1, rc = img.cols - t.cols + 1;
    struct Tap { int i, j; float w; };
    std::vector<Tap> taps;
    taps.reserve(t.total());
    for (int i = 0; i < t.rows; i++) {
        const float *tp = t.ptr<float>(i);
        for (int j = 0; j < t.cols; j++) if (tp[j] != 0.f) taps.push_back({i, j, tp[j]});
    }
    // direct cost against the DFT's (about three transforms of the image)
    if ((double)rr * rc * taps.size() > 40.0 * img.total() * std::log2((double)img.total() + 2)) {
        cv::matchTemplate(img, t, result, cv::TM_CCORR);
        return;
    }
    result.create(rr, rc, CV_32FC1);
    for (int y = 0; y < rr; y++) {
        float *rp = result.ptr<float>(y);
        std::fill(rp, rp + rc, 0.f);
        for (const Tap &k : taps) {
            const float *ip = img.ptr<float>(y + k.i) + k.j;
            const float w = k.w;
            for (int x = 0; x < rc; x++) rp[x] += w * ip[x];
        }
    }
}

inline cv::Mat CCorr(const cv::Mat &img, const cv::Mat &t) {
    cv::Mat r;
    CCorr(img, t, r);
    return r;
}

}  // namespace fastcorr
