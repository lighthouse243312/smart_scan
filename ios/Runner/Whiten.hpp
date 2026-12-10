// Whitens a photographed page — shadows, uneven light and colour cast removed, print and pen kept
// at full depth — then sharpens it at the stroke scale. Android: ShadowRemover.kt (keep the two in
// step).
//
// The paper's own colour is estimated per channel and divided out:
//  - a closing at about one letter's height (dark strokes thinner than a letter go, the paper
//    stays — a hand's shadow is far wider than a letter, so it stays in the estimate and is divided
//    out with its sharp edge: a Gaussian estimate, the earlier method, smeared that edge into a
//    grey halo and was pulled dark by dense text);
//  - each channel on its own, so a shadow's or a lamp's colour cast goes too, while ink keeps its
//    hue (it is darker than the paper in its own way);
//  - what shading the division leaves on the paper is measured on the page (most of a page is
//    paper: the bulk of the darkness values) and mapped to white, ink stretched over the rest;
//  - a picture printed on the page (a portrait on a CV) is a large dark region too, but unlike a
//    shadow it is not flat inside: measured, the paper estimate's mean gradient inside a shadow
//    was 3-7 (a wooden desk 10), inside a photo 22-24 — such regions keep the page's paper colour
//    as their reference, so they keep their tones instead of being whitened;
//  - an unsharp mask at the stroke width last, so the shadow and its noise are not sharpened.
// The text height is measured on the page (median height of dark blobs), never assumed.
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace whiten {

constexpr int kWork = 1000;            // analysis size (long side) for the paper estimate
constexpr double kPictureGrad = 14.0;  // mean gradient inside a dark region above which it is a picture
constexpr double kSolidDark = 0.45;    // a solid fill: darker than this share of the paper, a few letters wide
constexpr float kFloorDevs = 5.0f;     // shading left on the paper: median + this many robust deviations
constexpr float kFloorCap = 0.25f;     // ... but never more darkness than this mapped to white
constexpr double kInkGamma = 1.5;      // brightness^gamma: deepens ink, paper stays white
constexpr double kSharpen = 0.8;       // unsharp-mask amount at the stroke width
constexpr double kBwRamp = 18.0;       // grey levels either side of the black/white threshold

/// Median height of dark blobs (letters) of `gray` at the working scale `s`.
inline double TextHeight(const cv::Mat &gray, double s) {
    cv::Mat g;
    cv::resize(gray, g, cv::Size(), s, s, cv::INTER_AREA);
    cv::Mat bw;
    const int block = (std::max(g.cols, g.rows) / 30) | 1;
    cv::adaptiveThreshold(g, bw, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY_INV, block, 15);
    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(bw, labels, stats, centroids, 8);
    std::vector<int> hs;
    for (int i = 1; i < n; i++) {
        const int w = stats.at<int>(i, cv::CC_STAT_WIDTH), h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        if (h >= 4 && h < g.rows / 10 && w < g.cols / 10 && stats.at<int>(i, cv::CC_STAT_AREA) > 6) hs.push_back(h);
    }
    if (hs.size() < 20) return g.rows / 60.0;   // hardly any text: about a line of a page
    std::nth_element(hs.begin(), hs.begin() + hs.size() / 2, hs.end());
    return hs[hs.size() / 2];
}

inline cv::Mat Whiten(const cv::Mat &src) {
    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    const double s = std::min(1.0, (double)kWork / std::max(src.cols, src.rows));
    const double th = TextHeight(gray, s);   // at the working scale
    // the paper's colour, per channel
    cv::Mat small, paper;
    cv::resize(src, small, cv::Size(), s, s, cv::INTER_AREA);
    const int kk = std::max(3, (int)std::lround(th)) | 1;
    const cv::Mat letter = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(kk, kk));
    cv::morphologyEx(small, paper, cv::MORPH_CLOSE, letter);
    cv::medianBlur(paper, paper, kk);
    // pictures on the page keep the page's paper colour as reference (see above)
    {
        cv::Mat pg;
        cv::cvtColor(paper, pg, cv::COLOR_BGR2GRAY);
        std::vector<uchar> v(pg.begin<uchar>(), pg.end<uchar>());
        const size_t q = v.size() * 95 / 100;
        std::nth_element(v.begin(), v.begin() + q, v.end());
        const double pageLevel = v[q];
        cv::Mat gx, gy, mag;
        cv::Sobel(pg, gx, CV_32F, 1, 0);
        cv::Sobel(pg, gy, CV_32F, 0, 1);
        cv::magnitude(gx, gy, mag);
        cv::Mat labels, stats, centroids;
        const int n = cv::connectedComponentsWithStats(pg < 0.85 * pageLevel, labels, stats, centroids, 8);
        cv::Mat pictures = cv::Mat::zeros(pg.size(), CV_8U);
        const cv::Mat band = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * kk + 1, 2 * kk + 1));
        for (int i = 1; i < n; i++) {
            if (stats.at<int>(i, cv::CC_STAT_AREA) < 0.005 * pg.total()) continue;
            cv::Mat region = labels == i, inner;
            cv::erode(region, inner, band);   // its inside, away from its own edge
            if (cv::countNonZero(inner) < 50 || cv::mean(mag, inner)[0] <= kPictureGrad) continue;
            pictures |= region;
        }
        // solid dark fills (a black notice with white text): their own estimate is a speckle of
        // black and the letters the closing spread, and dividing by it made coloured noise; found
        // on the page itself, median-filtered at the letter size so the letters vanish
        {
            cv::Mat sg, fl, fs, fc;
            cv::cvtColor(small, sg, cv::COLOR_BGR2GRAY);
            cv::medianBlur(sg, sg, kk);
            const int m = cv::connectedComponentsWithStats(sg < kSolidDark * pageLevel, fl, fs, fc, 8);
            for (int i = 1; i < m; i++) {
                if (fs.at<int>(i, cv::CC_STAT_AREA) < 4 * th * th) continue;
                if (fs.at<int>(i, cv::CC_STAT_WIDTH) < 2 * th || fs.at<int>(i, cv::CC_STAT_HEIGHT) < 2 * th) continue;
                pictures |= (fl == i);
            }
        }
        if (cv::countNonZero(pictures)) {
            cv::dilate(pictures, pictures, band);
            // the page's paper colour: the brightest of the estimate, per channel
            cv::Scalar pageColour;
            std::vector<cv::Mat> ch;
            cv::split(paper, ch);
            for (int c = 0; c < 3; c++) {
                std::vector<uchar> w(ch[c].begin<uchar>(), ch[c].end<uchar>());
                std::nth_element(w.begin(), w.begin() + q, w.end());
                pageColour[c] = w[q];
            }
            paper.setTo(pageColour, pictures);
        }
    }
    cv::GaussianBlur(paper, paper, cv::Size(0, 0), std::max(1.0, 0.25 * th));
    cv::resize(paper, paper, src.size(), 0, 0, cv::INTER_LINEAR);
    cv::Mat f, p, d;
    src.convertTo(f, CV_32FC3);
    paper.convertTo(p, CV_32FC3);
    p += cv::Scalar(1, 1, 1);
    cv::divide(f, p, d, 1.0);
    cv::min(d, 1.0, d);
    d = cv::Scalar(1, 1, 1) - d;   // darkness: 0 = paper .. 1 = black
    // the shading left on the paper: median + 4 robust deviations of the darkness
    cv::Mat dg;
    cv::cvtColor(d, dg, cv::COLOR_BGR2GRAY);
    std::vector<float> v;
    const int step = std::max(1, std::max(dg.cols, dg.rows) / 500);
    for (int y = 0; y < dg.rows; y += step)
        for (int x = 0; x < dg.cols; x += step) v.push_back(dg.at<float>(y, x));
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    const float med = v[v.size() / 2];
    for (float &x : v) x = std::fabs(x - med);
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    const float mad = v[v.size() / 2];
    const float floor = std::min(kFloorCap, med + kFloorDevs * 1.4826f * mad);
    d = (d - cv::Scalar(floor, floor, floor)) * (1.0 / (1.0 - floor));
    cv::max(d, 0.0, d);
    cv::min(d, 1.0, d);
    cv::Mat b = cv::Scalar(1, 1, 1) - d;
    // ink deepened: the paper (1) stays white, faint and mid-tone strokes get darker
    cv::pow(b, kInkGamma, b);
    cv::Mat out;
    b.convertTo(out, CV_8UC3, 255.0);
    // sharpen at the stroke width (about a sixth of the text height, at full size)
    const double stroke = th / s / 6.0;
    cv::Mat blurred;
    cv::GaussianBlur(out, blurred, cv::Size(0, 0), std::max(0.8, stroke));
    cv::addWeighted(out, 1.0 + kSharpen, blurred, -kSharpen, 0, out);
    return out;
}

/// The page look the user picked: "bright" (whitened, the default), "gray" (whitened, then grey)
/// or "bw" (whitened, then black ink on white with soft edges, threshold by Otsu).
inline cv::Mat Enhance(const cv::Mat &src, const std::string &filter) {
    cv::Mat white = Whiten(src);
    if (filter != "gray" && filter != "bw") return white;
    cv::Mat g;
    cv::cvtColor(white, g, cv::COLOR_BGR2GRAY);
    if (filter == "bw") {
        cv::Mat bin;
        const double t = cv::threshold(g, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        // a steep ramp around the threshold instead of a hard cut: edges stay smooth
        const double lo = std::max(0.0, t - kBwRamp), gain = 255.0 / (2 * kBwRamp);
        g.convertTo(g, CV_8U, gain, -lo * gain);
    }
    cv::Mat out;
    cv::cvtColor(g, out, cv::COLOR_GRAY2BGR);
    return out;
}

}  // namespace whiten
