package com.example.beacon_smart_scan.imageprocessing

import com.example.beacon_smart_scan.imageprocessing.HandwritingMask.releasing
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.geometry.Geometry
import org.opencv.imgproc.Imgproc
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Crops a photographed page to the sheet's own edges. Mirrors ios/Runner/PageCrop.hpp and
 * ml/prototype/page_crop.py — keep the three in step.
 *
 * A picture from the photo library is usually the sheet on a desk or in a hand: background around
 * it, the sheet's outline a perspective quad. Squared by a homography, that quad is the page. A
 * picture that already is just the page (scanner output, a CamScanner export) is returned
 * unchanged, and so is one where no quad can be trusted: a crop must never cut printed content.
 *
 * 1. Paper mask, at a working size: background = clearly more colourful than the sheet, or clearly
 *    darker than its shadows (the phone's shadow darkens paper but leaves it colourless), both
 *    measured on the middle of the picture; the component under the centre, holes filled.
 * 2. Candidate sides: long straight edges (Canny + Hough, plus the mask's outline) merged into
 *    lines, and the four frame borders for a sheet that runs out of the frame.
 * 3. Every top / bottom / left / right combination of the strongest lines, scored by its IoU with
 *    the paper mask times how much of its sides real edges support.
 * 4. Sanity: convex, near-right angles, a fair share of the frame, matching the mask well; a quad
 *    that is (almost) the whole frame means there is no background to remove.
 * 5. Warp at full resolution; the output sides are the quad's longer opposite sides.
 *
 * All sizes are relative to the working image, never fixed pixel counts.
 */
object PageCropper {
    private const val WORK = 1000
    private const val MIN_AREA = 0.20
    private const val FULL_AREA = 0.99
    private const val MIN_IOU = 0.85
    private const val MAX_ANGLE_DEV = 30.0
    private const val LINES_PER_SIDE = 7

    private class Line(px: Double, py: Double, dx: Double, dy: Double, val support: Double, val frame: Boolean = false) {
        val px = px; val py = py
        val dx: Double; val dy: Double
        init { val n = hypot(dx, dy); this.dx = dx / n; this.dy = dy / n }
    }

    private fun intersect(a: Line, b: Line): DoubleArray? {
        val det = a.dx * -b.dy + b.dx * a.dy
        if (abs(det) < 1e-9) return null
        val rx = b.px - a.px; val ry = b.py - a.py
        val t = (rx * -b.dy + b.dx * ry) / det
        return doubleArrayOf(a.px + t * a.dx, a.py + t * a.dy)
    }

    private fun percentile(v: FloatArray, q: Double): Float {
        if (v.isEmpty()) return 0f
        val s = v.sortedArray()
        val idx = q / 100.0 * (s.size - 1)
        val lo = floor(idx).toInt(); val hi = min(lo + 1, s.size - 1)
        return (s[lo] + (s[hi] - s[lo]) * (idx - lo)).toFloat()
    }

    fun cropToPage(inputPath: String, outputPath: String): Map<String, Any> {
        val src = ImageIO.readOrThrow(inputPath)
        return releasing(src) {
            val (dst, how) = cropToPage(src)
            releasing(dst) { ImageIO.writeOrThrow(dst, outputPath) }
            mapOf("outputPath" to outputPath, "method" to how)
        }
    }

    /** The page cut out of [img] (a new Mat) and how: "crop", or why it was left unchanged. */
    fun cropToPage(img: Mat): Pair<Mat, String> {
        val s = WORK.toDouble() / max(img.cols(), img.rows())
        val small = Mat(); val blur = Mat()
        Imgproc.resize(img, small, Size(), s, s, Imgproc.INTER_AREA)
        Imgproc.medianBlur(small, blur, max(3, (min(small.rows(), small.cols()) / 50) or 1))
        small.release()
        return releasing(blur) {
            val mask = paperMask(blur) ?: return@releasing Pair(img.clone(), "nomask")
            releasing(mask) {
                val edges = edgeMap(blur, mask)
                val fit = releasing(edges) { bestQuad(mask, edges) } ?: return@releasing Pair(img.clone(), "noquad")
                val (iou, q) = fit
                val frameArea = mask.cols().toDouble() * mask.rows()
                val area = abs(polyArea(q))
                when {
                    iou < MIN_IOU -> Pair(img.clone(), "iou")
                    area < MIN_AREA * frameArea -> Pair(img.clone(), "small")
                    area > FULL_AREA * frameArea -> Pair(img.clone(), "full")
                    else -> Pair(warp(img, q, s), "crop")
                }
            }
        }
    }

    private fun polyArea(q: Array<DoubleArray>): Double {
        var a = 0.0
        for (i in 0 until 4) { val p = q[i]; val r = q[(i + 1) % 4]; a += p[0] * r[1] - r[0] * p[1] }
        return a / 2
    }

    private fun warp(img: Mat, quad: Array<DoubleArray>, s: Double): Mat {
        // one working pixel inward, so no sliver of the background stays along the edges
        val cx = quad.sumOf { it[0] } / 4; val cy = quad.sumOf { it[1] } / 4
        val q = quad.map {
            val dx = cx - it[0]; val dy = cy - it[1]; val n = hypot(dx, dy)
            Point((it[0] + dx / n) / s, (it[1] + dy / n) / s)
        }
        fun dist(a: Point, b: Point) = hypot(a.x - b.x, a.y - b.y)
        val ow = max(dist(q[1], q[0]), dist(q[2], q[3])).roundToInt()
        val oh = max(dist(q[3], q[0]), dist(q[2], q[1])).roundToInt()
        val srcQ = MatOfPoint2f(*q.toTypedArray())
        val dstQ = MatOfPoint2f(Point(0.0, 0.0), Point(ow - 1.0, 0.0), Point(ow - 1.0, oh - 1.0), Point(0.0, oh - 1.0))
        val m = Geometry.getPerspectiveTransform(srcQ, dstQ)
        val out = Mat()
        Imgproc.warpPerspective(img, out, m, Size(ow.toDouble(), oh.toDouble()), Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE)
        releasing(srcQ, dstQ, m) {}
        return out
    }

    /** The sheet (255) at the working size; null when there is none. */
    private fun paperMask(blur: Mat): Mat? {
        val h = blur.rows(); val w = blur.cols()
        val lab = Mat(); Imgproc.cvtColor(blur, lab, Imgproc.COLOR_BGR2Lab)
        val bytes = ByteArray(h * w * 3); lab.get(0, 0, bytes); lab.release()
        val L = FloatArray(h * w); val chroma = FloatArray(h * w)
        for (i in 0 until h * w) {
            // OpenCV 8-bit Lab: L scaled to 0..255, a and b offset by 128
            L[i] = (bytes[3 * i].toInt() and 0xff).toFloat()
            val a = (bytes[3 * i + 1].toInt() and 0xff) - 128f
            val b = (bytes[3 * i + 2].toInt() and 0xff) - 128f
            chroma[i] = hypot(a, b)
        }
        // the sheet's own colour and lightness: the middle of the picture
        val x0 = (0.3 * w).toInt(); val x1 = (0.7 * w).toInt(); val y0 = (0.3 * h).toInt(); val y1 = (0.7 * h).toInt()
        val cc = FloatArray((x1 - x0) * (y1 - y0)); val cl = FloatArray(cc.size)
        var k = 0
        for (y in y0 until y1) for (x in x0 until x1) { cc[k] = chroma[y * w + x]; cl[k] = L[y * w + x]; k++ }
        val cMed = percentile(cc, 50.0); val cSpread = percentile(cc, 90.0) - cMed
        val lDark = percentile(cl, 5.0)   // the darkest of the sheet: its shadows
        val cThr = cMed + max(3f * cSpread, 6f); val lThr = 0.6f * lDark
        val paper = ByteArray(h * w) { if (chroma[it] > cThr || L[it] < lThr) 0 else 255.toByte() }
        val paperM = Mat(h, w, CvType.CV_8U); paperM.put(0, 0, paper)
        val labels = Mat(); val stats = Mat(); val cents = Mat()
        val n = Imgproc.connectedComponentsWithStats(paperM, labels, stats, cents, 8, CvType.CV_32S)
        paperM.release()
        if (n <= 1) { releasing(labels, stats, cents) {}; return null }
        val lab32 = IntArray(h * w); labels.get(0, 0, lab32)
        var c = lab32[(h / 2) * w + w / 2]
        if (c == 0) {
            var best = 0.0
            for (i in 1 until n) { val a = stats.get(i, Imgproc.CC_STAT_AREA)[0]; if (a > best) { best = a; c = i } }
        }
        releasing(labels, stats, cents) {}
        val sheet = Mat(h, w, CvType.CV_8U); sheet.put(0, 0, ByteArray(h * w) { if (lab32[it] == c) 255.toByte() else 0 })
        val cnts = ArrayList<MatOfPoint>(); val hier = Mat()
        Imgproc.findContours(sheet, cnts, hier, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE)
        sheet.release(); hier.release()
        if (cnts.isEmpty()) return null
        val big = cnts.indices.maxByOrNull { Geometry.contourArea(cnts[it]) }!!
        val filled = Mat.zeros(h, w, CvType.CV_8U)
        Imgproc.drawContours(filled, cnts, big, Scalar(255.0), Imgproc.FILLED)
        cnts.forEach { it.release() }
        return filled
    }

    private fun edgeMap(blur: Mat, mask: Mat): Mat {
        val gray = Mat(); Imgproc.cvtColor(blur, gray, Imgproc.COLOR_BGR2GRAY)
        val gx = Mat(); val gy = Mat(); val mag = Mat()
        Imgproc.Sobel(gray, gx, CvType.CV_32F, 1, 0)
        Imgproc.Sobel(gray, gy, CvType.CV_32F, 0, 1)
        Core.magnitude(gx, gy, mag)
        val v = FloatArray(mag.total().toInt()); mag.get(0, 0, v)
        val hi = percentile(v, 97.0).toDouble()
        val edges = Mat.zeros(gray.size(), CvType.CV_8U)
        if (hi > 0) Imgproc.Canny(gray, edges, 0.5 * hi, hi, 3, true)
        val outline = Mat()
        Imgproc.morphologyEx(mask, outline, Imgproc.MORPH_GRADIENT, Mat.ones(3, 3, CvType.CV_8U))
        Core.bitwise_or(edges, outline, edges)
        releasing(gray, gx, gy, mag, outline) {}
        return edges
    }

    private fun candidateLines(edges: Mat): Pair<List<Line>, List<Line>> {
        val h = edges.rows(); val w = edges.cols(); val m = min(h, w)
        val segsM = Mat()
        Imgproc.HoughLinesP(edges, segsM, 1.0, PI / 360, (0.06 * m).toInt(), 0.12 * m, 0.02 * m)
        val segs = IntArray(segsM.total().toInt() * 4); if (segs.isNotEmpty()) segsM.get(0, 0, segs)
        segsM.release()
        // merge collinear segments: same direction (within 3 degrees) and offset (within 1 % of the size)
        class Group(val th: Double, val rho: Double, var length: Double, val pts: ArrayList<Point>)
        val merged = ArrayList<Group>()
        for (i in 0 until segs.size / 4) {
            val x1 = segs[4 * i].toDouble(); val y1 = segs[4 * i + 1].toDouble()
            val x2 = segs[4 * i + 2].toDouble(); val y2 = segs[4 * i + 3].toDouble()
            val len = hypot(x2 - x1, y2 - y1)
            val th = (atan2(y2 - y1, x2 - x1) + PI) % PI
            val rho = -sin(th) * x1 + cos(th) * y1
            val g = merged.firstOrNull { g ->
                var dth = abs(th - g.th); dth = min(dth, PI - dth)
                val rhoG = if (abs(th - g.th) < PI / 2) rho else -rho
                dth < 3 * PI / 180 && abs(rhoG - g.rho) < 0.01 * m
            }
            if (g != null) { g.length += len; g.pts.add(Point(x1, y1)); g.pts.add(Point(x2, y2)) }
            else merged.add(Group(th, rho, len, arrayListOf(Point(x1, y1), Point(x2, y2))))
        }
        val hz = ArrayList<Line>(); val vt = ArrayList<Line>()
        for (g in merged) {
            val pts = MatOfPoint2f(*g.pts.toTypedArray()); val l = Mat()
            Geometry.fitLine(pts, l, Geometry.DIST_L2, 0.0, 0.01, 0.01)
            val f = FloatArray(4); l.get(0, 0, f)
            releasing(pts, l) {}
            val line = Line(f[2].toDouble(), f[3].toDouble(), f[0].toDouble(), f[1].toDouble(), g.length)
            if (abs(f[0]) >= abs(f[1])) hz.add(line) else vt.add(line)
        }
        val hzK = hz.sortedByDescending { it.support }.take(LINES_PER_SIDE).toMutableList()
        val vtK = vt.sortedByDescending { it.support }.take(LINES_PER_SIDE).toMutableList()
        hzK += Line(0.0, 0.0, 1.0, 0.0, 0.0, true); hzK += Line(0.0, h - 1.0, 1.0, 0.0, 0.0, true)
        vtK += Line(0.0, 0.0, 0.0, 1.0, 0.0, true); vtK += Line(w - 1.0, 0.0, 0.0, 1.0, 0.0, true)
        return Pair(hzK, vtK)
    }

    private fun sideSupport(a: DoubleArray, b: DoubleArray, near: ByteArray, w: Int, h: Int, frame: Boolean): Double {
        if (frame) return 1.0
        val n = max(8, (hypot(b[0] - a[0], b[1] - a[1]) / 4).toInt())
        var inside = 0; var hit = 0
        for (i in 0 until n) {
            val t = 0.05 + 0.9 * i / (n - 1)
            val x = (a[0] + (b[0] - a[0]) * t).roundToInt(); val y = (a[1] + (b[1] - a[1]) * t).roundToInt()
            if (x < 0 || y < 0 || x >= w || y >= h) continue
            inside++
            if (near[y * w + x].toInt() != 0) hit++
        }
        return if (inside == 0) 0.0 else hit.toDouble() / inside * (inside.toDouble() / n)
    }

    private fun anglesOk(q: Array<DoubleArray>): Boolean {
        for (i in 0 until 4) {
            val a = q[(i + 3) % 4]; val b = q[i]; val c = q[(i + 1) % 4]
            val v1x = a[0] - b[0]; val v1y = a[1] - b[1]; val v2x = c[0] - b[0]; val v2y = c[1] - b[1]
            val cosA = (v1x * v2x + v1y * v2y) / (hypot(v1x, v1y) * hypot(v2x, v2y))
            val ang = acos(cosA.coerceIn(-1.0, 1.0)) * 180 / PI
            if (abs(ang - 90) > MAX_ANGLE_DEV) return false
        }
        return true
    }

    /** (IoU with the mask, quad tl/tr/br/bl in working coordinates) of the best candidate. */
    private fun bestQuad(mask: Mat, edges: Mat): Pair<Double, Array<DoubleArray>>? {
        val h = mask.rows(); val w = mask.cols(); val m = min(h, w)
        val (hz, vt) = candidateLines(edges)
        val nearM = Mat()
        Imgproc.dilate(edges, nearM, Mat.ones(3, 3, CvType.CV_8U), Point(-1.0, -1.0), max(1, (0.006 * m).toInt()))
        val near = ByteArray(h * w); nearM.get(0, 0, near); nearM.release()
        // IoU on a quarter-size mask (enough to rank candidates)
        val f = 0.25
        val msM = Mat(); Imgproc.resize(mask, msM, Size(), f, f, Imgproc.INTER_NEAREST)
        Imgproc.threshold(msM, msM, 0.0, 255.0, Imgproc.THRESH_BINARY)
        val qm = Mat.zeros(msM.size(), CvType.CV_8U); val tmp = Mat()
        val tol = 0.02 * m
        val midV = Line(w / 2.0, 0.0, 0.0, 1.0, 0.0); val midH = Line(0.0, h / 2.0, 1.0, 0.0, 0.0)
        var bestScore = -1.0; var best: Pair<Double, Array<DoubleArray>>? = null
        try {
            for (top in hz) for (bot in hz) {
                if (top === bot) continue
                val yt = intersect(top, midV) ?: continue; val yb = intersect(bot, midV) ?: continue
                if (yb[1] - yt[1] < 0.3 * h) continue
                for (lft in vt) for (rgt in vt) {
                    if (lft === rgt) continue
                    val xl = intersect(lft, midH) ?: continue; val xr = intersect(rgt, midH) ?: continue
                    if (xr[0] - xl[0] < 0.3 * w) continue
                    val q = arrayOf(
                        intersect(top, lft) ?: continue, intersect(top, rgt) ?: continue,
                        intersect(bot, rgt) ?: continue, intersect(bot, lft) ?: continue,
                    )
                    if (q.any { it[0] < -tol || it[0] > w - 1 + tol || it[1] < -tol || it[1] > h - 1 + tol }) continue
                    val contour = MatOfPoint(*q.map { Point(it[0].roundToInt().toDouble(), it[1].roundToInt().toDouble()) }.toTypedArray())
                    val convex = Geometry.isContourConvex(contour)
                    contour.release()
                    if (!convex || !anglesOk(q)) continue
                    qm.setTo(Scalar(0.0))
                    val scaled = MatOfPoint(*q.map { Point((it[0] * f).roundToInt().toDouble(), (it[1] * f).roundToInt().toDouble()) }.toTypedArray())
                    Imgproc.fillPoly(qm, listOf(scaled), Scalar(255.0))
                    scaled.release()
                    Core.bitwise_and(qm, msM, tmp); val inter = Core.countNonZero(tmp)
                    Core.bitwise_or(qm, msM, tmp); val uni = Core.countNonZero(tmp)
                    val iou = inter.toDouble() / max(1, uni)
                    val sides = arrayOf(Triple(top, q[0], q[1]), Triple(rgt, q[1], q[2]), Triple(bot, q[2], q[3]), Triple(lft, q[3], q[0]))
                    val sup = sides.sumOf { (line, a, b) -> sideSupport(a, b, near, w, h, line.frame) } / 4
                    val score = iou * (0.5 + 0.5 * sup)
                    if (score > bestScore) { bestScore = score; best = Pair(iou, q) }
                }
            }
        } finally {
            releasing(msM, qm, tmp) {}
        }
        return best
    }
}
