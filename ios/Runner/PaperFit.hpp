// Brings a cropped page to the exact A4 proportions (297 : 210) when it is close to them: a
// scanner's or the page cropper's outline is a few percent off when the photo was taken at an
// angle, and the page then looks squashed. The long side is kept, the short side resized. A page
// further than kTolerance from A4 (a receipt, a card, a Letter sheet, a book spread) is left
// unchanged. Android: PaperFit.kt (keep the two in step).
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>

namespace paperfit {

constexpr double kA4 = 297.0 / 210.0;
constexpr double kTolerance = 0.08;   // relative difference of the aspect ratio from A4

/// Resizes `src` to A4 into `out` and returns true; false (out untouched) when the page is not
/// close enough to A4, or already is.
inline bool FitA4(const cv::Mat &src, cv::Mat *out) {
    const int lng = std::max(src.cols, src.rows), shrt = std::min(src.cols, src.rows);
    if (shrt <= 0) return false;
    const double ratio = (double)lng / shrt;
    if (std::fabs(ratio / kA4 - 1.0) > kTolerance) return false;
    const int newShort = (int)std::lround(lng / kA4);
    if (newShort == shrt) return false;
    const cv::Size size = src.cols < src.rows ? cv::Size(newShort, lng) : cv::Size(lng, newShort);
    cv::resize(src, *out, size, 0, 0, newShort < shrt ? cv::INTER_AREA : cv::INTER_CUBIC);
    return true;
}

}  // namespace paperfit
