package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Whitens a photographed page — shadows, uneven light and colour cast removed, print and pen kept
 * at full depth — then sharpens it at the stroke scale. Port of ios/Runner/Whiten.hpp (see there
 * for why: the paper's colour per channel from a closing at about a letter's height, divided out;
 * a picture printed on the page — a dark region not flat inside — keeps the page's paper colour as
 * reference; the shading left on the paper, measured on the page, mapped to white; unsharp mask
 * last).
 */
object ShadowRemover {
    private const val WORK = 1000          // analysis size (long side) for the paper estimate
    private const val PICTURE_GRAD = 14.0  // mean gradient inside a dark region above which it is a picture
    private const val SOLID_DARK = 0.45    // a solid fill: darker than this share of the paper, a few letters wide
    private const val FLOOR_DEVS = 5f      // shading left on the paper: median + this many robust deviations
    private const val FLOOR_CAP = 0.25f    // ... but never more darkness than this mapped to white
    private const val INK_GAMMA = 1.5      // brightness^gamma: deepens ink, paper stays white
    private const val SHARPEN = 0.8        // unsharp-mask amount at the stroke width

    /** Median height of dark blobs (letters) of [gray] at the working scale [s]. */
    private fun textHeight(gray: Mat, s: Double): Double {
        val g = Mat(); val bw = Mat(); val labels = Mat(); val stats = Mat(); val cent = Mat()
        try {
            Imgproc.resize(gray, g, Size(), s, s, Imgproc.INTER_AREA)
            val block = (max(g.cols(), g.rows()) / 30) or 1
            Imgproc.adaptiveThreshold(g, bw, 255.0, Imgproc.ADAPTIVE_THRESH_MEAN_C, Imgproc.THRESH_BINARY_INV, block, 15.0)
            val n = Imgproc.connectedComponentsWithStats(bw, labels, stats, cent, 8, CvType.CV_32S)
            val st = IntArray(n * 5); stats.get(0, 0, st)
            val hs = ArrayList<Int>()
            for (i in 1 until n) {
                val w = st[i * 5 + Imgproc.CC_STAT_WIDTH]; val h = st[i * 5 + Imgproc.CC_STAT_HEIGHT]
                if (h >= 4 && h < g.rows() / 10 && w < g.cols() / 10 && st[i * 5 + Imgproc.CC_STAT_AREA] > 6) hs.add(h)
            }
            if (hs.size < 20) return g.rows() / 60.0   // hardly any text: about a line of a page
            hs.sort()
            return hs[hs.size / 2].toDouble()
        } finally {
            listOf(g, bw, labels, stats, cent).forEach { it.release() }
        }
    }

    private fun percentile95(m: Mat): Double {
        val b = ByteArray(m.total().toInt()); m.get(0, 0, b)
        val hist = IntArray(256); for (x in b) hist[x.toInt() and 0xff]++
        var acc = 0; val q = (b.size * 0.95).toInt()
        for (i in 0 until 256) { acc += hist[i]; if (acc > q) return i.toDouble() }
        return 255.0
    }

    /**
     * Pictures on the page (dark, not flat inside) and solid dark fills (a black notice with white
     * text in it) keep the page's paper colour as reference. A fill's own estimate is a speckle of
     * its black and its white letters (the closing spreads the letters), and dividing by it turned
     * the black into coloured noise; the fill is found on the page itself, median-filtered at the
     * letter size so its letters vanish.
     */
    private fun protectPictures(paper: Mat, small: Mat, kk: Int, th: Double, own: (Mat) -> Mat) {
        val pg = own(Mat()); Imgproc.cvtColor(paper, pg, Imgproc.COLOR_BGR2GRAY)
        val pageLevel = percentile95(pg)
        val gx = own(Mat()); val gy = own(Mat()); val mag = own(Mat())
        Imgproc.Sobel(pg, gx, CvType.CV_32F, 1, 0); Imgproc.Sobel(pg, gy, CvType.CV_32F, 0, 1)
        Core.magnitude(gx, gy, mag)
        val dark = own(Mat()); Core.compare(pg, Scalar(0.85 * pageLevel), dark, Core.CMP_LT)
        val labels = own(Mat()); val stats = own(Mat()); val cent = own(Mat())
        val n = Imgproc.connectedComponentsWithStats(dark, labels, stats, cent, 8, CvType.CV_32S)
        val pictures = own(Mat.zeros(pg.size(), CvType.CV_8U))
        val band = own(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(2.0 * kk + 1, 2.0 * kk + 1)))
        for (i in 1 until n) {
            if (stats.get(i, Imgproc.CC_STAT_AREA)[0] < 0.005 * pg.total()) continue
            val region = Mat(); Core.compare(labels, Scalar(i.toDouble()), region, Core.CMP_EQ)
            val inner = Mat(); Imgproc.erode(region, inner, band)   // its inside, away from its own edge
            if (Core.countNonZero(inner) >= 50 && Core.mean(mag, inner).`val`[0] > PICTURE_GRAD) Core.bitwise_or(pictures, region, pictures)
            region.release(); inner.release()
        }
        run {
            val sg = own(Mat()); Imgproc.cvtColor(small, sg, Imgproc.COLOR_BGR2GRAY); Imgproc.medianBlur(sg, sg, kk)
            val fill = own(Mat()); Core.compare(sg, Scalar(SOLID_DARK * pageLevel), fill, Core.CMP_LT)
            val fl = own(Mat()); val fs = own(Mat()); val fc = own(Mat())
            val m = Imgproc.connectedComponentsWithStats(fill, fl, fs, fc, 8, CvType.CV_32S)
            val st = IntArray(m * 5); fs.get(0, 0, st)
            for (i in 1 until m) {
                if (st[i * 5 + Imgproc.CC_STAT_AREA] < 4 * th * th) continue
                if (st[i * 5 + Imgproc.CC_STAT_WIDTH] < 2 * th || st[i * 5 + Imgproc.CC_STAT_HEIGHT] < 2 * th) continue
                val region = Mat(); Core.compare(fl, Scalar(i.toDouble()), region, Core.CMP_EQ)
                Core.bitwise_or(pictures, region, pictures); region.release()
            }
        }
        if (Core.countNonZero(pictures) == 0) return
        Imgproc.dilate(pictures, pictures, band)
        val ch = ArrayList<Mat>(); Core.split(paper, ch)
        val colour = Scalar(percentile95(ch[0]), percentile95(ch[1]), percentile95(ch[2]))
        ch.forEach { it.release() }
        paper.setTo(colour, pictures)
    }

    fun whiten(src: Mat): Mat {
        val t = ArrayList<Mat>()
        fun <T : Mat> own(m: T): T { t.add(m); return m }
        try {
            val gray = own(Mat()); Imgproc.cvtColor(src, gray, Imgproc.COLOR_BGR2GRAY)
            val s = min(1.0, WORK.toDouble() / max(src.cols(), src.rows()))
            val th = textHeight(gray, s)
            // the paper's colour, per channel
            val small = own(Mat()); Imgproc.resize(src, small, Size(), s, s, Imgproc.INTER_AREA)
            val kk = max(3, th.roundToInt()) or 1
            val paper = own(Mat())
            val kernel = own(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(kk.toDouble(), kk.toDouble())))
            Imgproc.morphologyEx(small, paper, Imgproc.MORPH_CLOSE, kernel)
            Imgproc.medianBlur(paper, paper, kk)
            protectPictures(paper, small, kk, th, ::own)
            Imgproc.GaussianBlur(paper, paper, Size(0.0, 0.0), max(1.0, 0.25 * th))
            Imgproc.resize(paper, paper, src.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val f = own(Mat()); val p = own(Mat()); val d = own(Mat())
            src.convertTo(f, CvType.CV_32FC3)
            paper.convertTo(p, CvType.CV_32FC3)
            Core.add(p, Scalar(1.0, 1.0, 1.0), p)
            Core.divide(f, p, d, 1.0)
            Core.min(d, Scalar(1.0, 1.0, 1.0), d)
            Core.subtract(Mat(d.size(), d.type(), Scalar(1.0, 1.0, 1.0)).also { own(it) }, d, d)   // darkness
            // the shading left on the paper: median + 4 robust deviations of the darkness
            val dg = own(Mat()); Imgproc.cvtColor(d, dg, Imgproc.COLOR_BGR2GRAY)
            val all = FloatArray(dg.total().toInt()); dg.get(0, 0, all)
            val step = max(1, max(dg.cols(), dg.rows()) / 500)
            val v = ArrayList<Float>()
            for (y in 0 until dg.rows() step step) for (x in 0 until dg.cols() step step) v.add(all[y * dg.cols() + x])
            v.sort()
            val med = v[v.size / 2]
            val dev = v.map { abs(it - med) }.sorted()
            val mad = dev[dev.size / 2]
            val floor = min(FLOOR_CAP, med + FLOOR_DEVS * 1.4826f * mad).toDouble()
            Core.subtract(d, Scalar(floor, floor, floor), d)
            Core.multiply(d, Scalar(1.0 / (1.0 - floor), 1.0 / (1.0 - floor), 1.0 / (1.0 - floor)), d)
            Core.max(d, Scalar(0.0, 0.0, 0.0), d)
            Core.min(d, Scalar(1.0, 1.0, 1.0), d)
            Core.subtract(Mat(d.size(), d.type(), Scalar(1.0, 1.0, 1.0)).also { own(it) }, d, d)
            // ink deepened: the paper (1) stays white, faint and mid-tone strokes get darker
            Core.pow(d, INK_GAMMA, d)
            val out = Mat(); d.convertTo(out, CvType.CV_8UC3, 255.0)
            // sharpen at the stroke width (about a sixth of the text height, at full size)
            val stroke = th / s / 6.0
            val blurred = own(Mat()); Imgproc.GaussianBlur(out, blurred, Size(0.0, 0.0), max(0.8, stroke))
            Core.addWeighted(out, 1.0 + SHARPEN, blurred, -SHARPEN, 0.0, out)
            return out
        } finally {
            t.forEach { it.release() }
        }
    }

    /**
     * The page look the user picked: "bright" (whitened, the default), "gray" (whitened, then
     * grey) or "bw" (whitened, then black ink on white with soft edges, threshold by Otsu).
     */
    fun enhance(src: Mat, filter: String): Mat {
        val white = whiten(src)
        if (filter != "gray" && filter != "bw") return white
        val g = Mat(); Imgproc.cvtColor(white, g, Imgproc.COLOR_BGR2GRAY); white.release()
        if (filter == "bw") {
            val bin = Mat()
            val t = Imgproc.threshold(g, bin, 0.0, 255.0, Imgproc.THRESH_BINARY or Imgproc.THRESH_OTSU)
            bin.release()
            // a steep ramp around the threshold instead of a hard cut: edges stay smooth
            val lo = max(0.0, t - BW_RAMP); val gain = 255.0 / (2 * BW_RAMP)
            g.convertTo(g, CvType.CV_8U, gain, -lo * gain)
        }
        val out = Mat(); Imgproc.cvtColor(g, out, Imgproc.COLOR_GRAY2BGR); g.release()
        return out
    }

    private const val BW_RAMP = 18.0   // grey levels either side of the black/white threshold

    fun removeShadow(inputPath: String, outputPath: String, filter: String = "bright"): Map<String, Any> {
        val src = ImageIO.readOrThrow(inputPath)
        try {
            val out = enhance(src, filter)
            try { ImageIO.writeOrThrow(out, outputPath) } finally { out.release() }
        } finally {
            src.release()
        }
        return mapOf("outputPath" to outputPath)
    }
}
